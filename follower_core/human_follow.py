#!/usr/bin/env python3
"""Human following: a camera preview in the browser, person tracking, a lockable target, and the
robot following the locked person.

    python human_follow.py                    # laptop webcam
    python human_follow.py --realsense        # colour + aligned depth
    python human_follow.py --detect           # also draw person boxes
    python human_follow.py --track            # also track people and lock a target
    python human_follow.py --track --hailo    # detect on the Pi's Hailo-8 (hailo-all)
    python human_follow.py --track --record clip.mp4      # also save the camera frames
    python human_follow.py --track --video clip.mp4 --video-step 2 --video-size 640x480

    python human_follow.py --follow           # the Pi's whole follower, but only zeros are sent
    python human_follow.py --follow --arm     # and it follows the locked person
    python human_follow.py --realsense --floor-check      # measure the camera mount

--follow is --realsense --track --hailo --drive --forward. Nothing moves, and no serial port is
opened, unless you pass --drive (or --follow); even then only zeros are sent without --arm. --drive
sends "V <v> <omega>" at 20 Hz in the MCU's wheel-speed loop and, alone, only turns in place toward
the locked person (see human_drive.py). --forward also drives: it keeps --distance (2.0 m) behind
the person at up to --max-v (0.7 m/s), never reverses, and stops and waits when the depth image
shows something in its path. That is the only obstacle sensing the robot has: it cannot see
closer than about 0.5 m or below its field of view. A target that is not a verified lock means
stop. The depth becomes obstacle points with the camera's real mount (--camera-height,
--camera-pitch, defaults in depth_camera.py); the preview draws the watched path as a yellow
box and the obstacle points red.

Open http://127.0.0.1:8080/ to view the stream. On the Pi, use the same SSH tunnel as
face_follow.py. Ctrl-C stops the server and releases the camera.
"""

import argparse
import csv
import json
import math
import queue
import statistics
import sys
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic, sleep, time_ns

import cv2
import numpy as np

from .depth_camera import (CAMERA_HEIGHT_M, CAMERA_PITCH_DEG, MAX_DEPTH_M, MIN_DEPTH_M,
                          ObstacleGuard, RealSenseCamera, fit_floor, height_m, mount_points,
                          person_distance)
from .human_drive import (DEAD_ZONE, FOLLOW_DISTANCE_M, HARD_MAX_OMEGA, HARD_MAX_V, MAX_FORWARD_V,
                         MAX_OMEGA, MIN_FORWARD_V, MIN_OMEGA, TOO_FAR_M, TURN_KP,
                         TURN_STOP_DEAD_ZONE, DriveCommand, Pilot, drive_loop, open_link,
                         stop_robot)
from .human_drive import VISION_TIMEOUT_S
from .mcu_link import SET_KEYS, parse_set
from .outer_loop_check import MAX_FRAME_TIME_S, read_camera, warm_up
from .outer_loop_stream import FrameBuffer
from . import person_target
from .person_target import (CONFIDENCE_THRESHOLD, DETECTION_FLOOR, HAILO_MODEL,
                           HailoPersonDetector, PersonDetector, PersonTracker, TargetLock,
                           follow_target, touches_edges)

# How long shutdown waits for the web-server thread to finish.
JOIN_TIMEOUT_S = 3.0
# A RealSense that stops delivering frames ("Frame didn't arrive") is restarted, with the
# robot held still, up to RECOVERY_LIMIT times within RECOVERY_WINDOW_S; a camera that
# keeps failing after that ends the run.
RECOVERY_LIMIT = 3
RECOVERY_WINDOW_S = 30.0
RECOVERY_SETTLE_S = 1.0      # let the USB device finish going away before reopening it
FLOOR_CHECK_EVERY = 5        # --floor-check fits the floor on every Nth frame ...
FLOOR_CHECK_KEEP = 15        # ... and shows the median of the last few fits

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>human following</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; background:#111; color:#eee;
         font-family: ui-sans-serif, system-ui, sans-serif;
         display:flex; flex-direction:column; align-items:center; gap:12px; padding:16px; }
  h1 { font-size:16px; font-weight:500; margin:0; }
  img { max-width:100%; height:auto; border-radius:8px; border:1px solid #333; }
  p { font-size:13px; color:#999; margin:0; text-align:center; max-width:70ch; line-height:1.6; }
  button { font:inherit; padding:6px 14px; margin:0 4px; border-radius:6px;
           border:1px solid #444; background:#222; color:#eee; cursor:pointer; }
</style></head>
<body>
  <h1>Human following &mdash; camera preview</h1>
  <img src="/stream.mjpg" alt="live colour and depth view">
  <!--controls-->
  <p>Left: colour camera. Right: aligned depth when using RealSense;
     the depth panel is blank in webcam mode. With --detect, green boxes mark people;
     with --track they carry IDs and the locked target is orange.</p>
</body></html>
"""

# Shown only with --track. The buttons send a request; the capture loop acts on it.
CONTROLS = """<div>
    <button onclick="fetch('/lock', {method: 'POST'})">Lock target</button>
    <button onclick="fetch('/release', {method: 'POST'})">Release</button>
  </div>"""


# With --start-gate the page has Start and Stop buttons: until Start, locking works but nothing
# moves, is logged or is recorded; Stop ends the run.
GATE_CONTROLS = """<div>
    <button onclick="fetch('/start', {method: 'POST'})">Start</button>
    <button onclick="fetch('/stop', {method: 'POST'})">Stop</button>
  </div>"""


class RunState:
    """The Start and Stop buttons of --start-gate."""

    def __init__(self):
        self.started = threading.Event()
        self.stop_requested = False


class CloudPreview:
    """Hand the HTTP thread a matched depth/color frame on demand."""

    stride = 4

    def __init__(self):
        self.requested = threading.Event()
        self.latest = None

    def offer(self, bgr, depth_m, intrinsics):
        if not self.requested.is_set() or intrinsics is None:
            return
        self.requested.clear()
        # draw_preview edits the color frame. Depth is a fresh array on every read.
        colors = bgr[::self.stride, ::self.stride].copy()
        self.latest = (monotonic(), time_ns(), colors, depth_m, intrinsics)

    def read(self):
        self.requested.set()
        frame = self.latest
        if frame is None or monotonic() - frame[0] > VISION_TIMEOUT_S:
            return None
        _, stamp_ns, colors, depth_m, intrinsics = frame
        # camera_link axes are forward, left, up. The URDF adds the mount translation and pitch.
        x, y, z, _, _, valid = mount_points(depth_m, intrinsics, 0.0, 0.0, stride=self.stride)
        points = np.empty((np.count_nonzero(valid), 4), dtype="<f4")
        points[:, 0], points[:, 1], points[:, 2] = x[valid], y[valid], z[valid]
        blue, green, red = colors[valid].astype(np.uint32).T
        points.view("<u4")[:, 3] = (red << 16) | (green << 8) | blue
        return stamp_ns, points.tobytes()


cloud_preview = CloudPreview()
buffer = FrameBuffer()
stop_event = threading.Event()
# Wakes the web-server thread on the first published image, or when capture ends.
startup_event = threading.Event()
# "lock" and "release" requests from the browser buttons, handled by the capture loop.
commands = queue.SimpleQueue()
# The latest drive request, for the --drive send loop.
drive_command = DriveCommand()
run_state = RunState()

PERSON_COLOUR = (0, 255, 0)        # BGR
TARGET_COLOUR = (0, 165, 255)
OBSTACLE_COLOUR = (0, 0, 255)
CORRIDOR_COLOUR = (0, 220, 255)    # the watched path, drawn see-through
CORRIDOR_DIM = (0, 150, 175)       # its near face and the edges that join the two faces
CORRIDOR_ALPHA = 0.25


def draw_preview(frame, depth_m, rate_hz, frame_time_s, boxes=(), notes=(), source="webcam",
                 marks=None, corridor=None):
    """Colour/depth panels with the same white text style as the old follower.

    boxes are (x, y, width, height, label, colour, thickness) tuples drawn on the colour
    panel; notes are extra lines of text under the two standard ones; marks are (row, column)
    pixels painted red on the colour panel (the obstacle points), each as one sample's 4x4 patch;
    corridor is a depth_camera.corridor_outline Corridor, drawn as a see-through floor fill and
    thin outlines of the watched box (far face bright, near face and joining edges dim), so the
    picture stays visible.
    """
    if depth_m is None:
        panel = np.zeros_like(frame)
        caption = f"{source} | depth unavailable"
    else:
        usable = np.isfinite(depth_m) & (depth_m >= MIN_DEPTH_M) & (depth_m <= MAX_DEPTH_M)
        panel = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_m, alpha=255.0 / MAX_DEPTH_M), cv2.COLORMAP_JET)
        caption = f"RealSense | depth {usable.mean():.0%}"
    if frame_time_s > MAX_FRAME_TIME_S:
        caption += " | stale frame"

    if corridor is not None:
        footprint, far, near = corridor
        if far is not None and near is not None:
            for start, end in zip(near, far):
                cv2.line(frame, tuple(int(c) for c in start), tuple(int(c) for c in end),
                         CORRIDOR_DIM, 1, cv2.LINE_AA)
            cv2.polylines(frame, [np.array(near, dtype=np.int32)], True, CORRIDOR_DIM, 1,
                          cv2.LINE_AA)
        if footprint is not None:
            shade = frame.copy()
            cv2.fillPoly(shade, [np.array(footprint, dtype=np.int32)], CORRIDOR_COLOUR)
            cv2.addWeighted(shade, CORRIDOR_ALPHA, frame, 1 - CORRIDOR_ALPHA, 0, frame)
            cv2.polylines(frame, [np.array(footprint, dtype=np.int32)], True, CORRIDOR_COLOUR, 1,
                          cv2.LINE_AA)
        if far is not None:
            cv2.polylines(frame, [np.array(far, dtype=np.int32)], True, CORRIDOR_COLOUR, 1,
                          cv2.LINE_AA)
    if marks is not None and len(marks):
        painted = np.zeros(frame.shape[:2], dtype=np.uint8)
        painted[marks[:, 0], marks[:, 1]] = 1
        painted = cv2.dilate(painted, np.ones((4, 4), dtype=np.uint8))
        frame[painted > 0] = OBSTACLE_COLOUR

    for x, y, width, height, label, colour, thickness in boxes:
        x, y, width, height = int(x), int(y), int(width), int(height)
        cv2.rectangle(frame, (x, y), (x + width, y + height), colour, thickness)
        cv2.putText(frame, label, (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    labels = [f"Camera preview | {rate_hz:.1f} Hz", caption, *notes]
    for row, label in enumerate(labels):
        position = (10, 26 + row * 28)
        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack((frame, panel))


def fit_frame(frame, width, height):
    """Crop the middle of the frame to the width:height shape, then scale it to that size.

    Used to replay a recording as a different camera would have seen it, for example a
    1920x1080 clip as the 640x480 picture the webcam and the D456 deliver."""
    frame_height, frame_width = frame.shape[:2]
    if frame_width * height > width * frame_height:            # too wide: trim the sides
        keep = round(frame_height * width / height)
        left = (frame_width - keep) // 2
        frame = frame[:, left:left + keep]
    elif frame_width * height < width * frame_height:          # too tall: trim top, bottom
        keep = round(frame_width * height / width)
        top = (frame_height - keep) // 2
        frame = frame[top:top + keep]
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def times_path(video_path):
    return Path(f"{video_path}.times.csv")


class VideoFile:
    """A recorded clip in place of the camera.

    Each frame keeps its time in the clip: from the .times.csv that --record writes, or
    from the frame rate. The tracker and lock therefore see the real gaps between frames,
    and the results do not depend on how fast this computer is. With pace=True playback
    waits for real time, so the page and its buttons work as with a live camera.
    """

    def __init__(self, path, step=1, size=None, pace=True):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Cannot open video {path}.")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.times = []
        if times_path(path).is_file():
            with open(times_path(path), newline="") as file:
                self.times = [float(row["time_s"]) for row in csv.DictReader(file)]
        self.step, self.size, self.pace = step, size, pace
        self.index = -1
        self.started = None

    def read(self):
        """(frame, seconds into the clip), or (None, None) after the last frame."""
        while True:
            ok, frame = self.capture.read()
            if not ok or frame is None:
                return None, None
            self.index += 1
            if self.index % self.step == 0:
                break
        if self.index < len(self.times):
            clip_time = self.times[self.index]
        else:
            clip_time = self.index / self.fps
        if self.pace:
            if self.started is None:
                self.started = monotonic() - clip_time
            delay = self.started + clip_time - monotonic()
            if delay > 0:
                sleep(delay)
        if self.size is not None:
            frame = fit_frame(frame, *self.size)
        return frame, clip_time

    def release(self):
        self.capture.release()


class Recorder:
    """Saves the camera's colour frames, untouched, for replay with --video.

    The capture rate varies with the work done per frame, so each frame's time goes into
    <file>.times.csv next to the video. Depth is not recorded."""

    def __init__(self, path):
        self.path = Path(path)
        self.writer = None
        self.times_file = None
        self.times = None
        self.started = None
        self.frames = 0

    def write(self, frame, now):
        if self.writer is None:
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                          30.0, (width, height))
            if not self.writer.isOpened():
                raise RuntimeError(f"Cannot write video {self.path}.")
            self.times_file = open(times_path(self.path), "w", newline="")
            self.times = csv.writer(self.times_file)
            self.times.writerow(("frame", "time_s"))
            self.started = now
        self.times.writerow((self.frames, round(now - self.started, 4)))
        self.writer.write(frame)
        self.frames += 1

    def release(self):
        if self.writer is not None:
            self.writer.release()
            self.times_file.close()


def recover_camera(camera, args, failures, now, error, camera_factory=RealSenseCamera,
                   camera_warm_up=warm_up):
    """Restart a RealSense that stopped delivering frames and return the new camera.

    Zeros reach the MCU for as long as this takes: the drive command goes stale after 0.4 s
    (and is zeroed here first). Raises when the camera keeps failing, which ends the run."""
    failures[:] = [t for t in failures if now - t < RECOVERY_WINDOW_S] + [now]
    if len(failures) > RECOVERY_LIMIT:
        raise RuntimeError(f"the camera failed {len(failures)} times within "
                           f"{RECOVERY_WINDOW_S:.0f} s; last error: {error}")
    print(f"camera error ({error}); restarting it, the robot is held still",
          file=sys.stderr, flush=True)
    if args.drive:
        drive_command.publish(0.0, "camera recovering", monotonic(), hard=True)
    try:
        camera.release()
    except Exception:            # a camera that has dropped off the bus may refuse to stop
        pass
    sleep(RECOVERY_SETTLE_S)
    camera = camera_factory()
    camera_warm_up(camera, True)
    return camera


def rounded(value, digits):
    """round() that leaves a missing value as an empty CSV cell."""
    return "" if value is None else round(value, digits)


class RunLog:
    """One CSV row per frame (--log): enough to see afterwards why the robot did what it did,
    and to measure frame rate, detection time, clothes match and distance on a real run."""

    COLUMNS = ("t_s", "rate_hz", "detect_ms", "persons", "state", "match", "offset",
               "distance_m", "omega", "reason")
    # With --forward: the speed actually sent, the filtered distance (distance_m stays the raw
    # reading, for the RMSE) and the nearest obstacle point in the path in metres, if any.
    FORWARD_COLUMNS = COLUMNS + ("v", "distance_hat_m", "obstacle_m")

    def __init__(self, path, forward=False):
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.forward = forward
        self.writer.writerow(self.FORWARD_COLUMNS if forward else self.COLUMNS)
        self.started = None

    def write(self, now, rate_hz, detect_ms, persons, lock, follow, distance, omega, reason,
              v=0.0, distance_hat=None, obstacle=None):
        if self.started is None:
            self.started = now
        row = (round(now - self.started, 3), round(rate_hz, 1), round(detect_ms, 1), persons,
               lock.state, rounded(lock.score, 3), rounded(follow.horizontal_error, 3),
               rounded(distance, 2), round(omega, 3), reason)
        if self.forward:
            row += (round(v, 3), rounded(distance_hat, 2), rounded(obstacle, 2))
        self.writer.writerow(row)
        self.file.flush()

    def release(self):
        self.file.close()


def size_text(box, depth_m, focal_px, frame_shape):
    """' 2.3 m 1.7 tall' for a person's box, with whatever depth can give: the distance
    needs valid depth over the torso, the height also needs a box that the top and bottom of
    the frame do not cut off. Empty without depth."""
    distance = person_distance(depth_m, box)
    if distance is None:
        return ""
    text = f" {distance:.1f}m"
    _, top, bottom = touches_edges(box, frame_shape)
    real_height = None if top or bottom else height_m(box[3], distance, focal_px)
    return text if real_height is None else f"{text} {real_height:.1f}tall"


def scene_overlay(people, tracks, lock, target, detect_ms, frame_shape=None, depth_m=None,
                  focal_px=None):
    """Boxes and text lines for the preview: raw detections, or tracks plus the lock state.

    tracks is None when tracking is off. Weak detections are for the tracker only, so they
    are neither drawn nor counted here. With depth, each tracked person's label also shows
    distance and height in metres (numbers to read, not yet used in any decision).
    """
    people = [p for p in people if p[4] >= person_target.CONFIDENCE_THRESHOLD]
    notes = [f"Persons: {len(people)} | detect {detect_ms:.0f} ms"]
    if tracks is None:
        boxes = [(x, y, w, h, f"{conf:.2f}", PERSON_COLOUR, 2) for x, y, w, h, conf in people]
        return boxes, notes

    boxes = []
    for track in tracks:
        x, y, w, h = track.box
        size = size_text(track.box, depth_m, focal_px, frame_shape) if frame_shape else ""
        if target is not None and track.id == target.id:
            boxes.append((x, y, w, h, f"TARGET #{track.id}{size}", TARGET_COLOUR, 3))
        else:
            boxes.append((x, y, w, h, f"#{track.id}{size}", PERSON_COLOUR, 2))
    match = "" if lock.score is None else f" | match {lock.score:.2f}"
    notes.append(f"Target: {lock.message}{match}")
    if frame_shape is not None:
        follow = follow_target(lock, target, frame_shape)
        notes.append(f"Follow: offset {follow.horizontal_error:+.2f}, "
                     f"height {follow.height_fraction:.2f}" if follow.valid else "Follow: stop")
    return boxes, notes


def apply_commands(lock, tracks, frame, now):
    """Carry out the lock and release requests that arrived from the browser."""
    while not commands.empty():
        if commands.get() == "lock":
            lock.request_lock(tracks, frame, now)
        else:
            lock.release()


def make_pilot(camera, args):
    """The driving decision for this run. Turn only without --forward; with it, the obstacle check
    for this camera's intrinsics and the mount (none, and so no driving, if the camera could not
    give its intrinsics)."""
    guard = None
    intrinsics = getattr(camera, "intrinsics", None)
    if args.forward and intrinsics is not None:
        guard = ObstacleGuard(intrinsics, args.camera_height, args.camera_pitch)
    return Pilot(max_v=args.max_v if args.forward else 0.0, guard=guard, distance=args.distance,
                 min_v=args.min_v, too_far=args.too_far, turn_kp=args.turn_kp,
                 max_omega=args.max_omega, min_omega=args.min_omega, dead_zone=args.dead_zone,
                 stop_zone=args.stop_zone)


def floor_text(fits):
    """'Floor: camera 0.62 m high, pitch 14.8 deg ...' from the median of recent fits."""
    height = statistics.median(f.height_m for f in fits)
    pitch = statistics.median(f.pitch_deg for f in fits)
    roll = statistics.median(f.roll_deg for f in fits)
    rms = statistics.median(f.rms_m for f in fits)
    return (f"Floor: camera {height:.2f} m high, pitch {pitch:.1f} deg down, "
            f"roll {roll:+.1f}, fit {rms * 100:.1f} cm")


def capture_loop(args, camera_factory=RealSenseCamera, hailo_factory=HailoPersonDetector,
                 on_request=None, on_preview=None, cpu_factory=PersonDetector, camera_warm_up=warm_up):
    """Capture, detect, track and stream until stopped. Returns True when a --video clip
    played to the end (a normal finish), False otherwise."""
    intervals = deque(maxlen=120)
    previous = None
    encode = [int(cv2.IMWRITE_JPEG_QUALITY), args.quality]
    camera = recorder = run_log = pilot = None
    detector = tracker = lock = None
    last_stream = float("-inf")
    stream_period = 1.0 / args.stream_fps if args.stream_fps > 0 else 0.0
    finished = False
    camera_failures = []
    floor_fits = deque(maxlen=FLOOR_CHECK_KEEP)
    frames = 0
    run_started = run_began = None         # --start-gate: when Start was pressed

    try:
        if args.log and not args.start_gate:
            run_log = RunLog(args.log, args.forward)
        if args.detect:
            # Load the model before opening the camera.
            detector = hailo_factory(args.hailo) if args.hailo else cpu_factory()
        if args.track:
            tracker, lock = PersonTracker(), TargetLock()
        if args.video:
            camera = VideoFile(args.video, args.video_step, args.video_size)
        else:
            camera = camera_factory() if args.realsense else cv2.VideoCapture(0)
            if not args.realsense and not camera.isOpened():
                raise RuntimeError("Cannot open webcam.")
            camera_warm_up(camera, args.realsense)
        if args.record and not args.start_gate:
            recorder = Recorder(args.record)
        if args.drive:
            pilot = make_pilot(camera, args)
        print("video playing" if args.video else "camera streaming", file=sys.stderr, flush=True)

        while not stop_event.is_set():
            frame_started = monotonic()
            if args.start_gate and run_started is None and run_state.started.is_set():
                # Start: from here the robot may move, and the log and the recording begin.
                run_started = run_began = frame_started
                if args.log:
                    run_log = RunLog(args.log, args.forward)
                if args.record:
                    recorder = Recorder(args.record)
                print("run started", file=sys.stderr, flush=True)
            waiting = args.start_gate and run_started is None
            if args.video:
                frame, clip_time = camera.read()
                depth_m = None
                if frame is None:
                    finished = True
                    print("video finished", file=sys.stderr, flush=True)
                    break
            else:
                try:
                    frame, depth_m = read_camera(camera, args.realsense)
                except RuntimeError as exc:
                    if not args.realsense:
                        raise
                    if on_request is not None:
                        on_request(0.0, 0.0, monotonic(), True)
                    camera = recover_camera(camera, args, camera_failures, monotonic(), exc,
                                            camera_factory, camera_warm_up)
                    if args.drive:
                        pilot = make_pilot(camera, args)
                    previous = None
                    continue
                if depth_m is not None:
                    cloud_preview.offer(frame, depth_m, camera.intrinsics)
                if recorder is not None:
                    recorder.write(frame, frame_started)

            now = monotonic()
            if previous is not None:
                intervals.append(now - previous)
            previous = now
            rate_hz = 0.0 if not intervals else 1 / statistics.fmean(intervals)

            # Detect every captured frame; --stream-fps limits only what is drawn and sent.
            people = tracks = target = decision = None
            detect_ms = v_sent = 0.0
            frames += 1
            if args.floor_check and depth_m is not None and frames % FLOOR_CHECK_EVERY == 0:
                fit = fit_floor(depth_m, camera.intrinsics) if camera.intrinsics else None
                if fit is not None:
                    floor_fits.append(fit)
                    if (len(floor_fits) == floor_fits.maxlen
                            and frames % (FLOOR_CHECK_EVERY * FLOOR_CHECK_KEEP) == 0):
                        print(floor_text(floor_fits), file=sys.stderr, flush=True)
            if detector is not None:
                detect_started = monotonic()
                people = detector.detect(frame)
                detected = monotonic()
                detect_ms = (detected - detect_started) * 1000
                if tracker is not None:
                    # A clip carries its own clock, so replay does not depend on speed here.
                    seen = clip_time if args.video else detected
                    tracks = tracker.update(people, seen)
                    apply_commands(lock, tracks, frame, seen)
                    target = lock.update(tracks, frame, seen)
                    follow = follow_target(lock, target, frame.shape)
                    box = None if target is None else target.box
                    if pilot is not None and waiting:
                        drive_command.publish(0.0, "waiting for Start", monotonic(), hard=True)
                    elif pilot is not None:
                        fresh = monotonic() - frame_started <= MAX_FRAME_TIME_S
                        v_sent = drive_command.read_sent()[0]
                        decision = pilot.step(follow, box, depth_m, now, fresh, v_sent)
                        drive_command.publish(decision.omega, decision.reason, monotonic(),
                                              v=decision.v, hard=decision.hard)
                    if pilot is not None and on_request is not None:
                        v, w, _, _, hard = drive_command.read()
                        on_request(v, w, getattr(camera, "sample_time", frame_started), hard)
                    if run_log is not None:
                        floor = person_target.CONFIDENCE_THRESHOLD
                        distance = decision.raw if decision else person_distance(depth_m, box)
                        extra = {}
                        if args.forward and decision is not None:
                            extra = dict(v=v_sent, distance_hat=decision.distance,
                                         obstacle=decision.obstacle and decision.obstacle.nearest)
                        run_log.write(now, rate_hz, detect_ms, sum(p[4] >= floor for p in people),
                                      lock, follow, distance, decision.omega if decision else 0.0,
                                      decision.reason if decision else "", **extra)

            # Keep capture independent of browser bandwidth, as in face_follow.py.
            published = monotonic()
            if published - last_stream < stream_period:
                continue
            last_stream = published
            boxes, notes = (), ()
            if people is not None:
                boxes, notes = scene_overlay(people, tracks, lock, target, detect_ms,
                                             frame.shape, depth_m,
                                             getattr(camera, "focal_px", None))
                if decision is not None:
                    mode = "preview" if args.preview_follow else ("ARMED" if args.arm else "safe, zeros sent")
                    notes.append(f"Drive: v {decision.v:.2f} (sent {v_sent:.2f}) m/s, "
                                 f"w {decision.omega:+.2f} rad/s ({decision.reason}) | {mode}")
                    notes.extend(note for note in (decision.note, drive_command.read_sent()[1])
                                 if note)
            if waiting:
                notes = [*notes, "Waiting for Start: nothing moves, is logged or is recorded"]
            elif args.start_gate:
                notes = [*notes, f"RUNNING {now - run_began:.1f} s"]
            if floor_fits:
                notes = [*notes, floor_text(floor_fits)]
            hits = None if decision is None or decision.obstacle is None \
                else decision.obstacle.pixels
            montage = draw_preview(frame, depth_m, rate_hz, now - frame_started, boxes, notes,
                                   "video" if args.video else "webcam", marks=hits,
                                   corridor=None if decision is None else decision.corridor)
            if args.stream_scale != 1.0:
                montage = cv2.resize(montage, None, fx=args.stream_scale, fy=args.stream_scale,
                                     interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", montage, encode)
            if not ok:
                raise RuntimeError("Cannot encode the camera preview.")
            buffer.publish(jpeg.tobytes())
            if on_preview is not None:
                on_preview(montage, jpeg, getattr(camera, "header", None))
            startup_event.set()
    except Exception as exc:
        print(f"capture stopped: {exc}", file=sys.stderr, flush=True)
    finally:
        stop_event.set()
        startup_event.set()
        if camera is not None:
            camera.release()
        if recorder is not None:
            recorder.release()
        if run_log is not None:
            run_log.release()
        if detector is not None:
            detector.close()
        print("camera released", file=sys.stderr, flush=True)
    return finished or run_state.stop_requested


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    controls = False                  # main() turns the lock buttons on with --track
    gated = False                     # and the Start and Stop buttons on with --start-gate

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        allowed = ("/lock", "/release") if self.controls else ()
        if self.gated:
            allowed += ("/start", "/stop")
        if self.path not in allowed:
            self.send_error(404)
            return
        if self.path == "/start":
            run_state.started.set()
        elif self.path == "/stop":
            run_state.stop_requested = True
            stop_event.set()
        else:
            commands.put(self.path.lstrip("/"))
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        if self.path == "/pointcloud.bin":
            snapshot = cloud_preview.read()
            if snapshot is None:
                self.send_response(204)
                self.end_headers()
                return
            stamp_ns, body = snapshot
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Frame-Time-Ns", str(stamp_ns))
            self.end_headers()
            try:
                self.wfile.write(body)
            except ConnectionError:
                self.close_connection = True
            return
        if self.path == "/command.json":
            v, omega, _, stamp, hard = drive_command.read()
            expires = stamp + VISION_TIMEOUT_S if math.isfinite(stamp) else 0.0
            if hard or stop_event.is_set() or monotonic() >= expires:
                v = omega = 0.0
            body = json.dumps(dict(v=v, omega=omega, expires=expires)).encode("ascii")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path in ("/", "/index.html"):
            body = PAGE.replace("<!--controls-->", (CONTROLS if self.controls else "")
                                + (GATE_CONTROLS if self.gated else ""))
            body = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path != "/stream.mjpg":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
        self.end_headers()
        sequence = 0
        try:
            while not stop_event.is_set():
                jpeg, sequence = buffer.wait_for_next(sequence, timeout=0.5)
                if jpeg is None:
                    continue
                self.wfile.write(b"--FRAME\r\n")
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except ConnectionError:
            # The viewer closed the tab (Windows aborts, Linux resets). Do not wait for
            # another request on a dead connection.
            self.close_connection = True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--realsense", action="store_true", help="RealSense colour + aligned depth.")
    add("--detect", action="store_true", help="Find people with YOLO26n and draw their boxes.")
    add("--track", action="store_true",
        help="Give people IDs and lock one target from the page (implies --detect).")
    add("--hailo", nargs="?", const=HAILO_MODEL, default=None, metavar="HEF",
        help=f"Detect on the Pi's Hailo-8 instead of the CPU, with this .hef (default "
             f"{HAILO_MODEL}); implies --detect.")
    add("--video", metavar="FILE", help="Replay a recorded clip instead of using a camera.")
    add("--video-step", type=int, default=1, metavar="N",
        help="With --video, use every Nth frame (2 turns 30 fps into 15).")
    add("--video-size", metavar="WxH",
        help="With --video, crop and scale frames to this size, e.g. 640x480 for what the webcam "
             "and the D456 deliver.")
    add("--record", metavar="FILE",
        help="Save the camera's colour frames to this .mp4 for --video.")
    add("--log", metavar="FILE",
        help="Write one CSV row per frame: rate, detection time, lock state, clothes match, "
             "offset, distance and the drive command.")
    add("--conf", type=float, default=CONFIDENCE_THRESHOLD,
        help="Least detection confidence to count as a person. Raise it if objects are boxed as "
             "people, lower it if real people are missed.")
    add("--follow", action="store_true",
        help="The Pi's whole follower: --realsense --track --hailo --drive --forward.")
    add("--preview-follow", action="store_true",
        help="Calculate the full follower request for visualization with the MCU disconnected.")
    add("--drive", action="store_true",
        help="Open the MCU serial port and send drive commands at 20 Hz (needs --track). Zeros "
             "only unless --arm; without --forward it only turns in place.")
    add("--arm", action="store_true",
        help="With --drive, really move toward the locked target. Lift the wheels first.")
    add("--forward", action="store_true",
        help="Also follow forward, keeping --distance behind the locked person and stopping for "
             "obstacles seen in the depth image (needs --drive and --realsense).")
    add("--distance", type=float, default=FOLLOW_DISTANCE_M,
        help="Metres to keep behind the person, 1.5 to 3.5.")
    add("--too-far", type=float, default=TOO_FAR_M, metavar="M",
        help="Farther than this many metres the robot waits (it keeps turning) instead of "
             f"driving up; at most {MAX_DEPTH_M:g} (the depth limit) and at least 0.5 m beyond "
             "--distance.")
    add("--max-v", type=float, default=MAX_FORWARD_V,
        help=f"Fastest forward speed in m/s, above 0 and at most {HARD_MAX_V}.")
    add("--min-v", type=float, default=MIN_FORWARD_V,
        help="Slowest forward speed in m/s: a smaller, non-zero request is zero (the wheels "
             "stall and lurch when asked for less), and a start begins at this. At most --max-v.")
    add("--turn-kp", type=float, default=TURN_KP,
        help="Turn rate per unit of offset, from the dead-zone edge.")
    add("--dead-zone", type=float, default=DEAD_ZONE,
        help="Offset (0-1) the person must be off-centre before it starts turning in place.")
    add("--stop-zone", type=float, default=TURN_STOP_DEAD_ZONE,
        help="Once turning in place, keep turning until the offset (0-1) is inside this, or the "
             "person crosses the centre. At most --dead-zone; equal to it turns it off.")
    add("--max-omega", type=float, default=MAX_OMEGA,
        help=f"Fastest turn in rad/s, at most {HARD_MAX_OMEGA}.")
    add("--min-omega", type=float, default=MIN_OMEGA,
        help="Slowest turn in rad/s: a smaller, non-zero request is raised to this (the motors "
             "cannot hold a slow turn), 0 turns it off.")
    add("--camera-height", type=float, default=CAMERA_HEIGHT_M, metavar="M",
        help="Height of the depth camera above the floor in metres (see depth_camera.py).")
    add("--camera-pitch", type=float, default=CAMERA_PITCH_DEG, metavar="DEG",
        help="How far the camera points down from level, in degrees (+ = down; - = up).")
    add("--start-gate", action="store_true",
        help="Add Start and Stop buttons to the page: until Start, locking works but nothing "
             "moves, is logged or is recorded; Stop ends the run (needs --track).")
    add("--floor-check", action="store_true",
        help="Fit the floor in the lower image and show the camera height and pitch it implies "
             "(needs --realsense; a clear, matte, flat floor).")
    add("--cfg", action="append", default=[], metavar="KEY=VALUE",
        help="Set a speed-loop value on the MCU for this run, after the usual ones, e.g. "
             f"--cfg LOW=32 --cfg KICK=60 (repeatable). Keys: {', '.join(SET_KEYS)}.")
    add("--port", default=None, help="MCU serial device; auto-detected if omitted.")
    add("--http-port", type=int, default=8080)
    add("--quality", type=int, default=70, help="JPEG quality, 1-100.")
    add("--stream-fps", type=float, default=8.0,
        help="MJPEG frames per second; 0 publishes every captured frame.")
    add("--stream-scale", type=float, default=0.6,
        help="Scale the streamed image, greater than 0 and at most 1.")
    args = parser.parse_args(argv)
    if args.preview_follow and (args.arm or args.drive or args.cfg):
        parser.error("--preview-follow leaves the MCU closed")
    if args.follow or args.preview_follow:
        args.realsense = args.track = args.drive = args.forward = True
        args.hailo = args.hailo or HAILO_MODEL
    if not 1 <= args.http_port <= 65535:
        parser.error("--http-port must be between 1 and 65535")
    if not 1 <= args.quality <= 100:
        parser.error("--quality must be between 1 and 100")
    if not math.isfinite(args.stream_fps) or args.stream_fps < 0:
        parser.error("--stream-fps must be finite and at least 0")
    if not math.isfinite(args.stream_scale) or not 0 < args.stream_scale <= 1:
        parser.error("--stream-scale must be greater than 0 and at most 1")
    if args.video and (args.realsense or args.record):
        parser.error("--video cannot be combined with --realsense or --record")
    if not args.video and (args.video_step != 1 or args.video_size):
        parser.error("--video-step and --video-size need --video")
    if args.video_step < 1:
        parser.error("--video-step must be at least 1")
    args.video_size = parse_size(parser, args.video_size)
    args.detect = args.detect or args.track or bool(args.hailo)
    if not math.isfinite(args.conf) or not DETECTION_FLOOR <= args.conf < 1:
        parser.error(f"--conf must be at least {DETECTION_FLOOR} and below 1")
    if args.arm and not args.drive:
        parser.error("--arm needs --drive")
    try:
        args.cfg = [parse_set(text) for text in args.cfg]
    except ValueError as exc:
        parser.error(f"--cfg: {exc}")
    if args.cfg and not args.drive:
        parser.error("--cfg needs --drive")
    if args.drive and not args.track:
        parser.error("--drive needs --track: it turns toward the locked target")
    if args.drive and args.video:
        parser.error("--drive cannot be combined with --video: a replay must not move the robot")
    if args.forward and not (args.drive and args.realsense):
        parser.error("--forward needs --drive and --realsense")
    if args.start_gate and not args.track:
        parser.error("--start-gate needs --track")
    if args.floor_check and not args.realsense:
        parser.error("--floor-check needs --realsense: it reads the depth image")
    if args.floor_check and args.arm:
        parser.error("--floor-check needs a clear floor, so it cannot be combined with --arm")
    if not math.isfinite(args.distance) or not 1.5 <= args.distance <= 3.5:
        parser.error("--distance must be between 1.5 and 3.5 metres")
    if not math.isfinite(args.max_v) or not 0 < args.max_v <= HARD_MAX_V:
        parser.error(f"--max-v must be above 0 and at most {HARD_MAX_V}")
    if not math.isfinite(args.too_far) or not args.distance + 0.5 <= args.too_far <= MAX_DEPTH_M:
        parser.error(f"--too-far must be from 0.5 m beyond --distance up to {MAX_DEPTH_M:g} m")
    if not math.isfinite(args.min_v) or not 0 < args.min_v <= args.max_v:
        parser.error("--min-v must be above 0 and at most --max-v")
    for name, value, low, high in (("--camera-height", args.camera_height, 0.1, 2.0),
                                   ("--camera-pitch", args.camera_pitch, -30.0, 60.0)):
        if not (math.isfinite(value) and low <= value <= high):
            parser.error(f"{name} must be between {low:g} and {high:g}")
    if not all(math.isfinite(x) for x in (args.turn_kp, args.dead_zone, args.max_omega)):
        parser.error("--turn-kp, --dead-zone and --max-omega must be finite")
    if args.turn_kp <= 0:
        parser.error("--turn-kp must be greater than 0")
    if not 0 <= args.dead_zone < 1:
        parser.error("--dead-zone must be at least 0 and below 1")
    if not (math.isfinite(args.stop_zone) and 0 <= args.stop_zone <= args.dead_zone):
        parser.error("--stop-zone must be from 0 up to --dead-zone")
    if not 0 < args.max_omega <= HARD_MAX_OMEGA:
        parser.error(f"--max-omega must be greater than 0 and at most {HARD_MAX_OMEGA}")
    if not (math.isfinite(args.min_omega) and 0 <= args.min_omega <= args.max_omega):
        parser.error("--min-omega must be from 0 up to --max-omega")
    return args


def parse_size(parser, text):
    """'640x480' -> (640, 480); None stays None."""
    if text is None:
        return None
    try:
        width, height = (int(part) for part in text.lower().split("x"))
    except ValueError:
        parser.error("--video-size must look like 640x480")
    if width < 32 or height < 32:
        parser.error("--video-size must be at least 32x32")
    return width, height


def serve_when_ready(server, port, serving):
    """Start the web server after the first frame is published, unless capture failed."""
    startup_event.wait()
    if stop_event.is_set():
        return
    serving.set()
    print(f"view: http://127.0.0.1:{port}/  (Ctrl-C to stop)", file=sys.stderr, flush=True)
    server.serve_forever()


def main():
    args = parse_args()
    person_target.CONFIDENCE_THRESHOLD = args.conf
    Handler.controls = args.track
    Handler.gated = args.start_gate
    server = None
    server_thread = None
    serving = threading.Event()
    link = drive_thread = None
    try:
        # Bind before opening the camera, so a busy port fails without starting capture.
        server = ThreadingHTTPServer(("127.0.0.1", args.http_port), Handler)
        server_thread = threading.Thread(
            target=serve_when_ready, args=(server, args.http_port, serving), daemon=True)
        server_thread.start()
        if args.drive and not args.preview_follow:
            try:
                link = open_link(args.port, extra_settings=args.cfg, forward=args.forward)
            except (ImportError, OSError, RuntimeError, ValueError, SystemExit) as exc:
                raise SystemExit(f"cannot open the MCU link: {exc}")
            # Zeros flow from here on, before vision has produced anything: the command
            # stream is the MCU's heartbeat.
            drive_thread = threading.Thread(
                target=drive_loop, daemon=True,
                args=(link, drive_command, args.arm, stop_event, args.max_omega,
                      args.max_v if args.forward else 0.0, args.min_v))
            drive_thread.start()
            action = (f"follow the locked target forward at up to {args.max_v} m/s"
                      if args.forward else "turn in place toward the locked target")
            print(f"ARMED: it will {action}. Ctrl-C stops it." if args.arm else
                  "safe: computing the drive commands, sending zeros",
                  file=sys.stderr, flush=True)
        # Capture and detection stay on this thread: on Windows, OpenCV's DNN ran about
        # three times slower when called from a worker thread. Ctrl-C lands here too, so
        # capture_loop releases the camera before anything else is shut down.
        if capture_loop(args):
            return
        started = buffer.wait_for_next(0, timeout=0)[0] is not None
        raise SystemExit("capture stopped; see the error above" if started
                         else "camera failed to start")
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        if drive_thread is not None:
            drive_thread.join(timeout=JOIN_TIMEOUT_S)
        if link is not None:
            stop_robot(link)
            link.close()
        if server is not None:
            if serving.is_set():
                server.shutdown()
            if server_thread is not None:
                server_thread.join(timeout=JOIN_TIMEOUT_S)
            server.server_close()
        print("stopped", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
