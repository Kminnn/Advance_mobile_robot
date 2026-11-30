"""Optional aligned RealSense capture and face-depth measurements."""

import math
from collections import namedtuple

import numpy as np


# Sent as a reference for the MCU; movement control lives on the MCU.
TARGET_DISTANCE_M = 2.0
# Depth sampling (application filters, not sensor accuracy specifications)
MIN_DEPTH_M = 0.2
MAX_DEPTH_M = 8.0
# Where the D456 sits on the robot (tape measure and a phone level, 2026-11-13: about 18 cm up and
# about 5 degrees above level, so -5 down). --camera-height and --camera-pitch override them;
# --floor-check measures them, but not on a polished floor, which reads as reflections.
CAMERA_HEIGHT_M = 0.18
CAMERA_PITCH_DEG = -5.0
FACE_REGION_FRACTION = 0.3
MIN_VALID_SAMPLES = 9
MIN_VALID_FRACTION = 0.5


class RealSenseCamera:
    def __init__(self):
        # Imported only in RealSense mode so the webcam still works without it.
        import pyrealsense2 as rs

        self.pipeline = rs.pipeline()
        self.started = False
        self.focal_px = None          # colour (= aligned depth) focal length, for metric sizes
        self.intrinsics = None        # (fx, fy, ppx, ppy) of the colour stream, for obstacle points
        self.last_color_number = None
        self.last_depth_number = None
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        try:
            profile = self.pipeline.start(config)
            self.started = True
            self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
            self.align = rs.align(rs.stream.color)
        except Exception:
            self.release()
            raise
        try:
            stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
            intrinsics = stream.get_intrinsics()
            self.focal_px = float(intrinsics.fy)
            self.intrinsics = (float(intrinsics.fx), self.focal_px,
                               float(intrinsics.ppx), float(intrinsics.ppy))
        except Exception:
            self.focal_px = None      # metric heights are then simply unavailable
            self.intrinsics = None    # and so is the obstacle check: forward driving refuses

    def read(self):
        frames = self.pipeline.wait_for_frames(timeout_ms=500)
        aligned = self.align.process(frames)
        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()
        if not color or not depth:
            raise RuntimeError("Missing RealSense color or depth frame.")
        color_number = color.get_frame_number()
        depth_number = depth.get_frame_number()
        if color_number == self.last_color_number or depth_number == self.last_depth_number:
            raise RuntimeError("Repeated RealSense frame; stopping.")
        self.last_color_number = color_number
        self.last_depth_number = depth_number
        image = np.asanyarray(color.get_data()).copy()
        depth_m = np.multiply(np.asanyarray(depth.get_data()), self.depth_scale, dtype=np.float32)
        return image, depth_m

    def release(self):
        if self.started:
            self.pipeline.stop()
            self.started = False


def person_distance(depth_m, box):
    """Median valid depth over a person's upper body, in metres, or None.

    The sample is the middle of the box, from 20% to 50% of its height: mostly torso, little
    background. Like face_distance, it needs enough valid samples to be trusted."""
    if depth_m is None or box is None:
        return None
    x, y, w, h = map(float, box[:4])
    if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    height, width = depth_m.shape
    x1 = max(0, min(width, math.floor(x + 0.35 * w)))
    x2 = max(0, min(width, math.ceil(x + 0.65 * w)))
    y1 = max(0, min(height, math.floor(y + 0.2 * h)))
    y2 = max(0, min(height, math.ceil(y + 0.5 * h)))
    region = depth_m[y1:y2, x1:x2]
    valid = region[np.isfinite(region) & (region >= MIN_DEPTH_M) & (region <= MAX_DEPTH_M)]
    if valid.size < max(MIN_VALID_SAMPLES, math.ceil(region.size * MIN_VALID_FRACTION)):
        return None
    return float(np.median(valid))


def height_m(box_height_px, distance_m, focal_px):
    """Real height in metres of something box_height_px tall at distance_m (pinhole model),
    or None without a distance or focal length. Only meaningful for a box that is not cut
    off by the frame."""
    if not distance_m or not focal_px or box_height_px <= 0:
        return None
    return float(box_height_px * distance_m / focal_px)


def face_distance(depth_m, face):
    """Median valid depth in a small centered face region, in meters."""
    if depth_m is None or face is None:
        return None
    x, y, w, h = map(float, face[:4])
    if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    height, width = depth_m.shape
    margin = (1 - FACE_REGION_FRACTION) / 2
    x1 = max(0, min(width, math.floor(x + margin * w)))
    x2 = max(0, min(width, math.ceil(x + (1 - margin) * w)))
    y1 = max(0, min(height, math.floor(y + margin * h)))
    y2 = max(0, min(height, math.ceil(y + (1 - margin) * h)))
    region = depth_m[y1:y2, x1:x2]
    valid = region[np.isfinite(region) & (region >= MIN_DEPTH_M) & (region <= MAX_DEPTH_M)]
    # Reject tiny patches and patches with fewer than half their samples valid.
    if valid.size < max(MIN_VALID_SAMPLES, math.ceil(region.size * MIN_VALID_FRACTION)):
        return None
    return float(np.median(valid))


# ---- Obstacle stop from depth alone (forward following) ----------------------------------
# There is no LiDAR on the robot, so the D456 depth image is the only thing that can see
# something in the way. It cannot see closer than about 0.5 m, nor below its field of view, nor
# a drop-off, so this stops for things that were visible while the robot approached. It is not
# a bumper (docs/safety.md).
OBSTACLE_STRIDE = 4               # every 4th pixel of 640x480: 160x120 points, well under 5 ms
OBSTACLE_MIN_HEIGHT_M = 0.05      # above the floor: lower than this is floor noise, not an object
OBSTACLE_MAX_HEIGHT_M = 1.2       # an overhanging table counts; the ceiling and lamps do not
# The robot is about 0.38 m wide (half 0.19) and may sit 0.1 m off the person's line, so
# something that touches the sweep of the body or just beside it counts.
CORRIDOR_HALF_WIDTH_M = 0.19 + 0.10
OBSTACLE_MIN_POINTS = 25          # a stray pixel or a speck must not stop the robot
# Stopping distance: braking at the 1.0 m/s^2 ramp, the 0.3 s from a depth frame to the wheels
# (frame, detector, 20 Hz send, MCU), and a margin for the camera's offset from the front edge
# and for depth error. About 0.6 m at 0.5 m/s and 0.8 m at 0.7 m/s.
BRAKE_DECEL_MPS2 = 1.0
REACTION_S = 0.3
STOP_MARGIN_M = 0.35
SLOW_BAND = 2.0                   # slow down linearly from SLOW_BAND x stop distance to the stop
# The camera being blind (a hand over the lens, something closer than MIN_DEPTH_M, a fogged
# window) shows up as missing depth right in front of the robot; that is a stop, not "clear".
# Measured on the robot (2026-11-12, camera 18 cm up, polished lab floor): the floor alone leaves
# 44-47% of the lower-centre image without depth (60% in the bottom rows), because the stereo
# sees reflections. A box 0.3 m from the lens reads valid, so a close object does NOT show up as
# missing depth; objects are caught by their points. 40% stopped the robot all the time on that
# floor, so this is set to catch real blindness only.
BLIND_FRACTION = 0.85
BLIND_ROWS = (0.6, 1.0)           # the lower-centre part of the image, as fractions of its size
BLIND_COLUMNS = (0.25, 0.75)
CLEAR_AFTER_S = 0.5               # free for this long before a stop is released
TARGET_DEPTH_TOLERANCE_M = 0.4    # box pixels this close to the person's distance are the person
TARGET_BOX_PAD = 0.1              # arms and legs reach a little outside the detector's box

Obstacle = namedtuple("Obstacle", "stop scale nearest count invalid reason pixels where")


def stop_distance(v):
    """Metres needed to stop from v m/s, margin included: v^2/(2a) + v*t + margin."""
    return v * v / (2 * BRAKE_DECEL_MPS2) + v * REACTION_S + STOP_MARGIN_M


def mount_points(depth_m, intrinsics, camera_height, pitch_deg, stride=OBSTACLE_STRIDE):
    """The decimated depth image as points in the robot frame: arrays of forward, left and
    height above the floor, then the full-resolution rows and columns they come from and a
    mask of valid depth.

    The camera is camera_height above the floor, pitched down by pitch_deg, looking along the
    robot's forward axis. A pixel's ray is (x', y', 1) in the camera frame (x right, y down, z
    forward); depth is the z coordinate, as the RealSense reports it."""
    fx, fy, ppx, ppy = intrinsics
    rows = np.arange(0, depth_m.shape[0], stride)
    columns = np.arange(0, depth_m.shape[1], stride)
    z = depth_m[::stride, ::stride].astype(np.float64)
    x = (columns[None, :] - ppx) / fx * z
    y = (rows[:, None] - ppy) / fy * z
    pitch = math.radians(pitch_deg)
    forward = z * math.cos(pitch) - y * math.sin(pitch)
    height = camera_height - z * math.sin(pitch) - y * math.cos(pitch)
    valid = np.isfinite(z) & (z >= MIN_DEPTH_M) & (z <= MAX_DEPTH_M)
    return forward, -x, height, rows, columns, valid


def project_to_image(intrinsics, camera_height, pitch_deg, forward, left, height):
    """The pixel (column, row) of a point in the robot frame (the inverse of mount_points), or
    None if it is behind the camera. forward and left in metres from the camera's spot on the
    floor, height above the floor."""
    fx, fy, ppx, ppy = intrinsics
    pitch = math.radians(pitch_deg)
    drop = camera_height - height                     # how far below the camera the point is
    z = forward * math.cos(pitch) + drop * math.sin(pitch)
    y = -forward * math.sin(pitch) + drop * math.cos(pitch)
    if z < 0.05:
        return None
    return ppx + fx * (-left) / z, ppy + fy * y / z


Corridor = namedtuple("Corridor", "footprint far near")


def corridor_outline(intrinsics, camera_height, pitch_deg, far_m, near_m=0.3):
    """The path the obstacle check watches, as pixel polygons for the preview: a Corridor of its
    footprint on the floor (a trapezoid, wide near the robot and narrow far away), the far face
    of the watched volume (OBSTACLE_MIN_HEIGHT_M to OBSTACLE_MAX_HEIGHT_M high) and its near
    face, which together with the far face makes a box. Each is a list of four (column, row)
    points, or None if a corner is behind the camera. Near things look bigger, so a point at the
    side of the path can lie outside the far face in the picture and still be inside the path;
    it is outside only if it is outside the whole box."""
    half = CORRIDOR_HALF_WIDTH_M

    def polygon(corners):
        points = [project_to_image(intrinsics, camera_height, pitch_deg, *c) for c in corners]
        if any(p is None for p in points):
            return None
        return [(max(-5000, min(5000, p[0])), max(-5000, min(5000, p[1]))) for p in points]

    def face(distance):
        return polygon(((distance, half, OBSTACLE_MIN_HEIGHT_M),
                        (distance, -half, OBSTACLE_MIN_HEIGHT_M),
                        (distance, -half, OBSTACLE_MAX_HEIGHT_M),
                        (distance, half, OBSTACLE_MAX_HEIGHT_M)))

    footprint = polygon(((near_m, half, 0.0), (near_m, -half, 0.0),
                         (far_m, -half, 0.0), (far_m, half, 0.0)))
    return Corridor(footprint, face(far_m), face(near_m))


def path_obstacle(depth_m, intrinsics, camera_height, pitch_deg, v, box=None, distance=None):
    """Is something in the robot's path, closer than it can stop? Returns an Obstacle.

    stop: stop now. scale: 1 when clear, falling to 0 at the stop distance for something inside
    the slow-down band. nearest: forward distance of the OBSTACLE_MIN_POINTS-th closest obstacle
    point (robust to stray pixels), or None. invalid: share of the lower-centre image without
    valid depth; too much of it stops the robot ("fail closed"). pixels: (row, column) of the
    obstacle points, for drawing them. where: (forward, left, height) in metres of the closest
    counted point, even when there are too few of them to stop, so a surprising stop can be read
    off as numbers (None without any). v is the speed the robot is, or is about to be, doing.

    box (x, y, w, h) and distance describe the person being followed: pixels inside the box
    whose depth is within TARGET_DEPTH_TOLERANCE_M of the person's are the person and are
    ignored. Anything else inside the box, such as something nearer, is not."""
    stop_d = stop_distance(max(0.0, v))
    forward, left, height, rows, columns, valid = mount_points(
        depth_m, intrinsics, camera_height, pitch_deg)

    top, bottom = (int(round(f * forward.shape[0])) for f in BLIND_ROWS)
    first, last = (int(round(f * forward.shape[1])) for f in BLIND_COLUMNS)
    band = valid[top:bottom, first:last]
    invalid = 1.0 - float(band.mean()) if band.size else 1.0

    candidate = (valid & (height >= OBSTACLE_MIN_HEIGHT_M) & (height <= OBSTACLE_MAX_HEIGHT_M)
                 & (np.abs(left) <= CORRIDOR_HALF_WIDTH_M) & (forward > 0)
                 & (forward <= SLOW_BAND * stop_d))
    if box is not None and distance is not None:
        x, y, w, h = map(float, box[:4])
        inside = ((columns[None, :] >= x - TARGET_BOX_PAD * w)
                  & (columns[None, :] <= x + (1 + TARGET_BOX_PAD) * w)
                  & (rows[:, None] >= y - TARGET_BOX_PAD * h)
                  & (rows[:, None] <= y + (1 + TARGET_BOX_PAD) * h))
        z = depth_m[::OBSTACLE_STRIDE, ::OBSTACLE_STRIDE]
        candidate &= ~(inside & (np.abs(z - distance) <= TARGET_DEPTH_TOLERANCE_M))
    hit_rows, hit_columns = np.nonzero(candidate)
    pixels = np.column_stack((rows[hit_rows], columns[hit_columns]))
    count = int(hit_rows.size)

    where = None
    if count:
        closest = int(np.argmin(forward[candidate]))
        where = (float(forward[candidate][closest]), float(left[candidate][closest]),
                 float(height[candidate][closest]))
    nearest, scale, reason = None, 1.0, "clear"
    if count >= OBSTACLE_MIN_POINTS:
        nearest = float(np.partition(forward[candidate], OBSTACLE_MIN_POINTS - 1)
                        [OBSTACLE_MIN_POINTS - 1])
        scale = max(0.0, min(1.0, (nearest - stop_d) / ((SLOW_BAND - 1) * stop_d)))
        if scale < 1.0:
            reason = "obstacle" if scale == 0.0 else "obstacle ahead, slowing"
    stop = scale == 0.0
    if not stop and invalid > BLIND_FRACTION:
        stop, scale, reason = True, 0.0, "blind: no depth in front"
    return Obstacle(stop, scale, nearest, count, invalid, reason, pixels, where)


class ObstacleGuard:
    """path_obstacle with the release delay: once it says stop, the robot stays stopped until
    CLEAR_AFTER_S has passed without another stop, so a flickering reading cannot start and stop
    it again. check() is called once per frame with that frame's time."""

    def __init__(self, intrinsics, camera_height, pitch_deg, clear_after_s=CLEAR_AFTER_S):
        self.intrinsics = intrinsics
        self.camera_height = camera_height
        self.pitch_deg = pitch_deg
        self.clear_after_s = clear_after_s
        self.last_stop = float("-inf")

    def check(self, depth_m, now, v, box=None, distance=None):
        result = path_obstacle(depth_m, self.intrinsics, self.camera_height, self.pitch_deg, v,
                               box, distance)
        if result.stop:
            self.last_stop = now
        elif now - self.last_stop < self.clear_after_s:
            return result._replace(stop=True, scale=0.0, reason="obstacle (waiting to clear)")
        return result


FLOOR_BAND_ROWS = (0.55, 0.95)    # --floor-check fits the lower part of the image ...
FLOOR_BAND_COLUMNS = (0.2, 0.8)   # ... away from the edges, where depth is least reliable
FLOOR_MIN_POINTS = 500
# Floor farther than this is ignored: with a low camera looking almost level, the lower image
# reaches the horizon, and depth noise out there (and the floor running out of range) swamps the
# plane. The obstacle check only looks about 1.5 m ahead anyway.
FLOOR_MAX_RANGE_M = 3.0
# Furniture and walls in the lower image are not the floor. Random three-point planes pick the
# one that most points lie on (within FLOOR_INLIER_M), as long as it is floor-like: tilted no
# more than FLOOR_MAX_PITCH_DEG from the camera's forward axis and FLOOR_MAX_ROLL_DEG sideways.
FLOOR_TRIES = 200
FLOOR_INLIER_M = 0.04
FLOOR_MAX_PITCH_DEG = 30.0
FLOOR_MAX_ROLL_DEG = 15.0
FloorFit = namedtuple("FloorFit", "height_m pitch_deg roll_deg rms_m points")


def fit_floor(depth_m, intrinsics, stride=OBSTACLE_STRIDE):
    """Fit a plane to the lower image band and return the camera mount it implies: a FloorFit
    (height above the floor, pitch down, roll, residual, points used), or None without enough
    valid depth. In camera coordinates the floor is cos(p)*y + sin(p)*z = H, so
    y = a + b*x + c*z with c = -tan(p) and a = H/cos(p); b is the sideways tilt. The plane is
    found by RANSAC (the largest floor-like plane, so chairs and walls in the picture do not
    drag it) and then refitted to its points, dropping those more than 2 sigma off. The fit
    error it reports is of those points: about 1 cm on a flat floor, and a large one still means
    the picture is mostly not floor."""
    fx, fy, ppx, ppy = intrinsics
    height, width = depth_m.shape
    rows = np.arange(int(FLOOR_BAND_ROWS[0] * height), int(FLOOR_BAND_ROWS[1] * height), stride)
    columns = np.arange(int(FLOOR_BAND_COLUMNS[0] * width), int(FLOOR_BAND_COLUMNS[1] * width),
                        stride)
    z = depth_m[np.ix_(rows, columns)].astype(np.float64)
    x = (columns[None, :] - ppx) / fx * z
    y = (rows[:, None] - ppy) / fy * z
    keep = np.isfinite(z) & (z >= MIN_DEPTH_M) & (z <= FLOOR_MAX_RANGE_M)
    if keep.sum() < FLOOR_MIN_POINTS:
        return None
    x, y, z = x[keep], y[keep], z[keep]
    design = np.column_stack((np.ones_like(x), x, z))
    generator = np.random.default_rng(0)               # the same picture gives the same answer
    use, best = None, 0
    for _ in range(FLOOR_TRIES):
        picked = generator.choice(x.size, 3, replace=False)
        try:
            trial = np.linalg.solve(design[picked], y[picked])
        except np.linalg.LinAlgError:
            continue
        if (abs(trial[2]) > math.tan(math.radians(FLOOR_MAX_PITCH_DEG))
                or abs(trial[1]) > math.tan(math.radians(FLOOR_MAX_ROLL_DEG))):
            continue
        inliers = np.abs(y - design @ trial) <= FLOOR_INLIER_M
        if inliers.sum() > best:
            use, best = inliers, int(inliers.sum())
    if use is None or best < FLOOR_MIN_POINTS:
        return None
    for _ in range(3):
        a, b, c = np.linalg.lstsq(design[use], y[use], rcond=None)[0]
        residual = y - design @ np.array((a, b, c))
        sigma = float(np.sqrt(np.mean(residual[use] ** 2)))
        use = np.abs(residual) <= max(2 * sigma, 0.005)
        if use.sum() < FLOOR_MIN_POINTS:
            return None
    pitch = math.atan(-c)
    return FloorFit(float(a * math.cos(pitch)), math.degrees(pitch), math.degrees(math.atan(b)),
                    float(np.sqrt(np.mean(residual[use] ** 2))), int(use.sum()))

