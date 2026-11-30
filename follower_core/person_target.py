"""Find people in a camera frame, track them, and choose one to follow.

Four stages, in order, each a section below:
  1. PersonDetector  YOLO26n through OpenCV: a frame in, person boxes out
                     (HailoPersonDetector does the same on the Pi's Hailo-8)
  2. PersonTracker   BoT-SORT-style tracking: an ID for each person that lasts across frames
  3. appearance()    a colour signature of a person's clothes, learned at lock time
  4. TargetLock      picks one person as the target, checks every frame that it is still
                     the same person, and reports a FollowTarget (or "stop")

Boxes are x, y, width, height in pixels of the camera frame, matching the layout of the
YuNet face detections. This module sees only the 2D colour image: no depth yet. It never
commands movement. human_follow.py draws the result and passes the lock requests in.

Only OpenCV and NumPy are needed at run time. The ONNX model is made once with
models/export_model.py, which is the only step that needs PyTorch. OpenCV 4.8 or newer
is required: the model loaded and gave the same boxes on 4.8.1, 4.10, 4.14 and 5.0.0, but
failed with a shape assertion on 4.6.0. The default export is used: YOLO26's NMS-free
export fails on OpenCV 4.8. The decoding below assumes the (1, 84, N) layout: four box
values then 80 class scores, with no separate objectness value.
"""

import math
from collections import namedtuple
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 1. Detection
# ---------------------------------------------------------------------------

# The model and its input size are fixed inside each ONNX file when it is exported. To change
# either, export a new file first (models/export_model.py <name> <size>); editing these
# values alone makes the loader look for a file that does not exist, or the model reject
# the input.
MODEL_NAME = "yolo26n"
INPUT_SIZE = 320
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / f"{MODEL_NAME}_{INPUT_SIZE}.onnx"
PERSON_CLASS = 0                 # COCO class index of "person"
# The detector keeps everything above DETECTION_FLOOR. The tracker needs the weak ones to
# hold on to a person who is partly hidden, but only detections at or above
# CONFIDENCE_THRESHOLD count as people: they are drawn, start tracks and match first.
DETECTION_FLOOR = 0.1
# Raised from 0.3 after the Pi showed boxes on a chair and a clothes hanger (0.5 was not
# enough). On the test clip, boxes under 0.5 are small and squarish ghosts, and the lock
# scores the same from 0.3 to 0.7, one frame worse at 0.8, and loses two events at 0.9.
# 0.65 is a guess inside that range; human_follow.py --conf tries other values.
CONFIDENCE_THRESHOLD = 0.65
NMS_THRESHOLD = 0.45
PAD_VALUE = 114                  # grey used by YOLO letterboxing
# The Hailo-8 model that hailo-all installs on the Pi (HailoPersonDetector).
HAILO_MODEL = "/usr/share/hailo-models/yolov8s_h8.hef"


def letterbox(frame, size=INPUT_SIZE):
    """Fit the frame into a size x size square without distorting it.

    Returns the square image, the scale applied, and the left/top padding, which
    decode() needs to map boxes back onto the original frame.
    """
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    square = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    square[top:top + new_height, left:left + new_width] = cv2.resize(
        frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    return square, scale, left, top


def decode(output, scale, left, top, frame_shape):
    """Turn the raw YOLO output (1, 84, N) into person boxes on the original frame.

    Each of the N candidates is cx, cy, w, h followed by 80 class scores (these models
    have no separate objectness value). Returns an (M, 5) float32 array of
    x, y, width, height, confidence, clipped to the frame.
    """
    candidates = output[0].T
    scores = candidates[:, 4 + PERSON_CLASS]
    keep = scores >= DETECTION_FLOOR
    candidates, scores = candidates[keep], scores[keep]
    if len(scores) == 0:
        return np.empty((0, 5), dtype=np.float32)

    boxes = np.stack((candidates[:, 0] - candidates[:, 2] / 2,
                      candidates[:, 1] - candidates[:, 3] / 2,
                      candidates[:, 2], candidates[:, 3]), axis=1)
    chosen = np.array(cv2.dnn.NMSBoxes(
        boxes.tolist(), scores.tolist(), DETECTION_FLOOR, NMS_THRESHOLD)).flatten()
    if len(chosen) == 0:
        return np.empty((0, 5), dtype=np.float32)

    height, width = frame_shape[:2]
    x1 = np.clip((boxes[chosen, 0] - left) / scale, 0, width)
    y1 = np.clip((boxes[chosen, 1] - top) / scale, 0, height)
    x2 = np.clip((boxes[chosen, 0] + boxes[chosen, 2] - left) / scale, 0, width)
    y2 = np.clip((boxes[chosen, 1] + boxes[chosen, 3] - top) / scale, 0, height)
    return np.stack((x1, y1, x2 - x1, y2 - y1, scores[chosen]), axis=1).astype(np.float32)


class PersonDetector:
    def __init__(self, model_path=MODEL_PATH):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Person model not found: {model_path}")
        self.net = cv2.dnn.readNet(str(model_path))

    def detect(self, frame):
        """Return an (N, 5) array of x, y, width, height, confidence for each detection.

        Includes weak ones (down to DETECTION_FLOOR) for the tracker; use
        CONFIDENCE_THRESHOLD to pick the ones that count as people."""
        square, scale, left, top = letterbox(frame)
        self.net.setInput(cv2.dnn.blobFromImage(
            square, 1 / 255, (INPUT_SIZE, INPUT_SIZE), swapRB=True))
        return decode(self.net.forward(), scale, left, top, frame.shape)

    def close(self):
        self.net = None


class HailoPersonDetector:
    """The same detector on the Hailo-8 accelerator (--hailo): same frame in, same
    x, y, width, height, confidence rows out, so the tracker and lock do not change.

    The model is a compiled .hef from the Hailo Model Zoo; hailo-all installs yolov8s_h8.hef
    (155 fps, 8 ms on the chip) and yolov6n_h8.hef (280 fps, 5 ms) under /usr/share/hailo-models.
    Both take a 640 x 640 RGB image and return finished person boxes: the non-max
    suppression runs on the chip, with a score threshold of 0.2 compiled into the file, so
    the weakest detections are stronger than the CPU detector's DETECTION_FLOOR. Needs the
    HailoRT Python library (hailo-all) and the device, so it runs on the Pi only.
    """

    def __init__(self, hef_path=HAILO_MODEL):
        hef_path = Path(hef_path)
        if not hef_path.is_file():
            raise FileNotFoundError(f"Hailo model not found: {hef_path}")
        try:
            from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface,
                                        InferVStreams, InputVStreamParams, OutputVStreamParams,
                                        VDevice)
        except ImportError as exc:
            raise RuntimeError("The HailoRT Python library is missing (on the Pi: "
                               "sudo apt install hailo-all).") from exc
        self._stack = ExitStack()
        try:
            hef = HEF(str(hef_path))
            device = self._stack.enter_context(VDevice())
            group = device.configure(
                hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]
            inputs = InputVStreamParams.make(group, format_type=FormatType.UINT8)
            outputs = OutputVStreamParams.make(group, format_type=FormatType.FLOAT32)
            source = hef.get_input_vstream_infos()[0]
            self._input, self.size = source.name, source.shape[0]
            self._output = hef.get_output_vstream_infos()[0].name
            self._pipeline = self._stack.enter_context(InferVStreams(group, inputs, outputs))
            self._stack.enter_context(group.activate(group.create_params()))
        except BaseException:
            self._stack.close()
            raise

    def detect(self, frame):
        """Return an (N, 5) array of x, y, width, height, confidence for each person."""
        square, scale, left, top = letterbox(frame, self.size)
        # The model wants RGB; OpenCV frames are BGR.
        batch = np.ascontiguousarray(square[:, :, ::-1])[np.newaxis]
        by_class = self._pipeline.infer({self._input: batch})[self._output][0]
        # One (n, 5) array per class: ymin, xmin, ymax, xmax (0-1 of the square), score.
        people = np.asarray(by_class[PERSON_CLASS], dtype=np.float32).reshape(-1, 5)
        people = people[people[:, 4] >= DETECTION_FLOOR]
        if len(people) == 0:
            return np.empty((0, 5), dtype=np.float32)
        height, width = frame.shape[:2]
        x1 = np.clip((people[:, 1] * self.size - left) / scale, 0, width)
        y1 = np.clip((people[:, 0] * self.size - top) / scale, 0, height)
        x2 = np.clip((people[:, 3] * self.size - left) / scale, 0, width)
        y2 = np.clip((people[:, 2] * self.size - top) / scale, 0, height)
        return np.stack((x1, y1, x2 - x1, y2 - y1, people[:, 4]), axis=1).astype(np.float32)

    def close(self):
        self._stack.close()


# ---------------------------------------------------------------------------
# 2. Tracking (BoT-SORT style)
#
# Follows the structure of BoT-SORT and ByteTrack: a Kalman filter on each person's box
# (centre, width, height and their speeds), then two rounds of matching by box overlap
# (IoU) with optimal assignment (Hungarian algorithm). The first round uses confident
# detections. The second uses weak ones, for tracks that were seen last time, so a person
# who is hard to see (partly hidden, at the frame edge) is not dropped. Only confident
# detections start new tracks.
#
# Not included: BoT-SORT's camera-motion compensation (it needs a moving camera to test)
# and its optional appearance matching (ReID). Two additions of ours: an unmatched track is
# also compared with where the person was last seen, because people who leave through a
# frame edge tend to return there, and a track is reported only after MIN_HITS sightings.
# Appearance is not used, so two people who cross closely or swap places can still
# exchange IDs.
#
# After N. Aharon et al., "BoT-SORT" (2022), and Y. Zhang et al., "ByteTrack" (2021).
# Written from the published method for this project; no code was copied from either.
# ---------------------------------------------------------------------------

# Starting values chosen without measurement; they need tuning on real clips.
MIN_IOU = 0.2             # least overlap for a confident detection to match a track
LOW_MATCH_IOU = 0.5       # least overlap for a weak detection to keep a track alive
MAX_AGE_S = 1.0           # how long an unseen track keeps its ID; keep below LOST_TIMEOUT_S
MIN_HITS = 2              # detections needed before a track is reported (hides flicker)

# Kalman noise as in BoT-SORT: fractions of the box size, per frame at 30 fps.
KF_POSITION_WEIGHT = 1 / 20
KF_VELOCITY_WEIGHT = 1 / 160
KF_FRAME_S = 1 / 30


def iou(a, b):
    """Intersection over union of two x, y, width, height boxes."""
    overlap_w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    overlap_h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if overlap_w <= 0 or overlap_h <= 0:
        return 0.0
    intersection = overlap_w * overlap_h
    return float(intersection / (a[2] * a[3] + b[2] * b[3] - intersection))


def assign(cost):
    """Match rows to columns at the least total cost (Hungarian algorithm).

    Returns (row, column) pairs. Every row of the smaller side is matched, so callers
    decide afterwards which pairs are good enough to keep.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.size == 0:
        return []
    transposed = cost.shape[0] > cost.shape[1]
    if transposed:
        cost = cost.T
    rows, columns = cost.shape                       # rows <= columns
    row_price, column_price = np.zeros(rows + 1), np.zeros(columns + 1)
    row_of = np.zeros(columns + 1, dtype=int)        # row_of[j]: row matched to column j
    came_from = np.zeros(columns + 1, dtype=int)
    for row in range(1, rows + 1):
        row_of[0] = row
        column = 0
        slack = np.full(columns + 1, np.inf)
        used = np.zeros(columns + 1, dtype=bool)
        while True:
            used[column] = True
            current_row, step, next_column = row_of[column], np.inf, 0
            for j in range(1, columns + 1):
                if not used[j]:
                    reduced = cost[current_row - 1, j - 1] - row_price[current_row] \
                        - column_price[j]
                    if reduced < slack[j]:
                        slack[j], came_from[j] = reduced, column
                    if slack[j] < step:
                        step, next_column = slack[j], j
            for j in range(columns + 1):
                if used[j]:
                    row_price[row_of[j]] += step
                    column_price[j] -= step
                else:
                    slack[j] -= step
            column = next_column
            if row_of[column] == 0:
                break
        while column:                                # walk back along the augmenting path
            previous = came_from[column]
            row_of[column] = row_of[previous]
            column = previous
    pairs = [(row_of[j] - 1, j - 1) for j in range(1, columns + 1) if row_of[j]]
    return [(c, r) for r, c in pairs] if transposed else pairs


def to_state_box(box):
    """x, y, width, height (top-left corner) -> centre x, centre y, width, height."""
    return np.array([box[0] + box[2] / 2, box[1] + box[3] / 2, box[2], box[3]], dtype=np.float64)


def to_corner_box(state):
    """centre x, centre y, width, height -> x, y, width, height (top-left corner)."""
    return np.array([state[0] - state[2] / 2, state[1] - state[3] / 2, state[2], state[3]])


def _noise_scale(state):
    width, height = max(state[2], 1.0), max(state[3], 1.0)
    return np.array([width, height, width, height])


def kalman_start(measurement):
    """Initial state (position known, speed unknown) and its uncertainty."""
    scale = _noise_scale(measurement)
    deviations = np.concatenate((2 * KF_POSITION_WEIGHT * scale,
                                 10 * KF_VELOCITY_WEIGHT / KF_FRAME_S * scale))
    return np.concatenate((measurement, np.zeros(4))), np.diag(deviations ** 2)


def kalman_predict(mean, covariance, seconds):
    """Move the state forward. Uncertainty grows with the box size and with the time."""
    seconds = max(seconds, 0.0)
    transition = np.eye(8)
    transition[:4, 4:] = np.eye(4) * seconds
    scale = _noise_scale(mean)
    deviations = np.concatenate((KF_POSITION_WEIGHT * scale,
                                 KF_VELOCITY_WEIGHT / KF_FRAME_S * scale))
    process = np.diag(deviations ** 2) * (seconds / KF_FRAME_S)
    return transition @ mean, transition @ covariance @ transition.T + process


def kalman_update(mean, covariance, measurement):
    """Blend a measured box (centre x, centre y, width, height) into the state."""
    observe = np.hstack((np.eye(4), np.zeros((4, 4))))
    noise = np.diag((KF_POSITION_WEIGHT * _noise_scale(mean)) ** 2)
    innovation = observe @ covariance @ observe.T + noise
    gain = np.linalg.solve(innovation, observe @ covariance).T
    mean = mean + gain @ (measurement - observe @ mean)
    return mean, covariance - gain @ innovation @ gain.T


class Track:
    def __init__(self, track_id, box, confidence, now):
        self.id = track_id
        self.box = np.asarray(box, dtype=np.float64)     # the latest detection, as seen
        self.confidence = float(confidence)
        self.created = now
        self.last_seen = now
        self.hits = 1
        self.misses = 0                                  # updates in a row without a match
        self.velocity = np.zeros(2)                      # centre speed, pixels per second
        self._mean, self._covariance = kalman_start(to_state_box(self.box))

    @property
    def centre(self):
        return self.box[:2] + self.box[2:] / 2

    def predicted_box(self, now):
        """Where the track should be now, from its Kalman state."""
        mean, _ = kalman_predict(self._mean, self._covariance, now - self.last_seen)
        return to_corner_box(mean)

    def candidate_boxes(self, now):
        """Where a returning person might show up: along their motion, or where they were
        last seen. Someone who walks out of the frame usually comes back in at the same edge,
        but the predicted box keeps sliding off-screen and would miss them."""
        return (self.predicted_box(now), self.box)

    def update(self, box, confidence, now):
        mean, covariance = kalman_predict(self._mean, self._covariance, now - self.last_seen)
        self._mean, self._covariance = kalman_update(mean, covariance, to_state_box(box))
        self.velocity = self._mean[4:6].copy()
        self.box = np.asarray(box, dtype=np.float64)
        self.confidence = float(confidence)
        self.last_seen = now
        self.hits += 1
        self.misses = 0


class PersonTracker:
    def __init__(self):
        self.tracks = []
        self._next_id = 1

    def update(self, detections, now):
        """Match this frame's detections to tracks. Returns the confirmed tracks seen now."""
        detections = np.asarray(detections, dtype=np.float64).reshape(-1, 5)
        confident = detections[detections[:, 4] >= CONFIDENCE_THRESHOLD]
        weak = detections[detections[:, 4] < CONFIDENCE_THRESHOLD]

        seen_last_time = {id(t) for t in self.tracks if t.misses == 0}
        left_tracks, left_confident = self._match(self.tracks, confident, MIN_IOU, now)
        retry = [t for t in left_tracks if id(t) in seen_last_time]
        self._match(retry, weak, LOW_MATCH_IOU, now)

        for track in self.tracks:
            if track.last_seen != now:
                track.misses += 1
        for detection in left_confident:
            self.tracks.append(Track(self._next_id, detection[:4], detection[4], now))
            self._next_id += 1

        self.tracks = [t for t in self.tracks if now - t.last_seen <= MAX_AGE_S]
        return [t for t in self.tracks if t.last_seen == now and t.hits >= MIN_HITS]

    @staticmethod
    def _match(tracks, detections, min_iou, now):
        """Match by overlap, update the matched tracks, and return what is left over."""
        if not tracks or len(detections) == 0:
            return list(tracks), list(detections)
        overlap = np.zeros((len(tracks), len(detections)))
        for i, track in enumerate(tracks):
            candidates = track.candidate_boxes(now)
            for j, detection in enumerate(detections):
                overlap[i, j] = max(iou(box, detection[:4]) for box in candidates)
        # A pair below the threshold costs far more than any real match, so the assignment
        # only uses one when it has no choice, and those pairs are dropped below.
        cost = np.where(overlap >= min_iou, 1 - overlap, 1000.0)
        matched_tracks, matched_detections = set(), set()
        for i, j in assign(cost):
            if overlap[i, j] >= min_iou:
                tracks[i].update(detections[j][:4], detections[j][4], now)
                matched_tracks.add(i)
                matched_detections.add(j)
        return ([t for i, t in enumerate(tracks) if i not in matched_tracks],
                [d for j, d in enumerate(detections) if j not in matched_detections])


# ---------------------------------------------------------------------------
# 3. Appearance
#
# A colour signature of a person's clothes: one histogram for the torso and one for the
# legs, each from the middle of the box so that little background gets in. Coloured pixels
# go into hue x saturation bins; grey, black and white pixels (low saturation or dark) go
# into brightness bins instead, because their hue is meaningless. Nothing about any
# particular colour is built in: the lock learns whatever the locked person wears.
#
# Colour cannot tell apart two people in the same uniform. The lock therefore only uses it
# with a margin (the best match must clearly beat everyone else) and stops when it cannot.
# ---------------------------------------------------------------------------

HUE_BINS, SATURATION_BINS, GREY_BINS = 16, 4, 4
GREY_SATURATION = 50       # below this saturation (0-255) a pixel counts as grey
DARK_VALUE = 50            # below this brightness (0-255) a pixel counts as black
TORSO_ROWS = (0.15, 0.50)  # fractions of the box height, measured from the top
LEGS_ROWS = (0.55, 0.85)
CENTRE_COLUMNS = (0.25, 0.75)
TORSO_WEIGHT = 0.6         # how much the torso counts against the legs in a comparison
MIN_APPEARANCE_PX = 12     # boxes narrower than this give no signature
EDGE_PX = 2                # a box this close to the frame border is cut off by it
SAMPLE_SIZE = (16, 24)     # crops are shrunk to this before counting, to bound the cost


def touches_edges(box, frame_shape):
    """Which frame borders cut the box: (left or right, top, bottom)."""
    height, width = frame_shape[:2]
    x, y, w, h = box
    sides = x <= EDGE_PX or x + w >= width - EDGE_PX
    return sides, y <= EDGE_PX, y + h >= height - EDGE_PX


def _histogram(crop):
    small = cv2.resize(crop, SAMPLE_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    hue, saturation, value = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    grey = (saturation < GREY_SATURATION) | (value < DARK_VALUE)
    colour_bin = (hue * HUE_BINS // 180) * SATURATION_BINS \
        + (saturation - GREY_SATURATION) * SATURATION_BINS // (256 - GREY_SATURATION)
    grey_bin = HUE_BINS * SATURATION_BINS + value * GREY_BINS // 256
    bins = np.where(grey, grey_bin, colour_bin)
    counts = np.bincount(bins, minlength=HUE_BINS * SATURATION_BINS + GREY_BINS)
    return counts / counts.sum()


def appearance(frame, box):
    """Torso and legs histograms of the person in box, or None if the box is too small.

    The legs part is None when the bottom of the frame cuts the box, because the lower
    half of a cut-off box is not where the legs are."""
    x, y, w, h = (float(v) for v in box[:4])
    if w < MIN_APPEARANCE_PX or h < 2 * MIN_APPEARANCE_PX:
        return None
    left, right = int(x + CENTRE_COLUMNS[0] * w), int(x + CENTRE_COLUMNS[1] * w)
    parts = []
    for top, bottom in (TORSO_ROWS, LEGS_ROWS):
        crop = frame[max(int(y + top * h), 0):max(int(y + bottom * h), 0),
                     max(left, 0):max(right, 0)]
        parts.append(_histogram(crop) if crop.size else None)
    if touches_edges(box, frame.shape)[2]:
        parts[1] = None
    return None if parts[0] is None else tuple(parts)


def similarity(a, b):
    """0 (nothing alike) to 1 (identical colours), from the Bhattacharyya coefficient."""
    torso = float(np.sum(np.sqrt(a[0] * b[0])))
    if a[1] is None or b[1] is None:
        return torso
    legs = float(np.sum(np.sqrt(a[1] * b[1])))
    return TORSO_WEIGHT * torso + (1 - TORSO_WEIGHT) * legs


# ---------------------------------------------------------------------------
# 4. Target lock
#
# States:
#   idle       no target
#   locked     the target is visible and verified: the only state in which to follow
#   uncertain  the target's track is visible but cannot be trusted: someone overlaps them,
#              someone merged with them, or their clothes stopped matching
#   searching  the target is not visible
#   lost       not verified for LOST_TIMEOUT_S; only a new lock request recovers
#
# The tracker ID alone is not trusted: on a real clip it jumped to another person when two
# people crossed. Identity rests on three checks instead:
#   continuity  near where the target was, and of a similar size. Size is compared with the
#               last full-size height, so a box cut off by the frame edge does not count.
#   appearance  clothes colour against samples collected while the target stood alone.
#   clearance   nobody of similar size overlapping the target.
# While locked, the ID is trusted only while the clothes still match and nobody overlaps.
# Otherwise any visible person, under any ID, can become the target again, but only by
# matching clearly better than everyone else for CONFIRM_S. Anything unclear leaves the
# robot stopped, because following the wrong person is worse than stopping.
#
# MAX_AGE_S (tracking) must stay below LOST_TIMEOUT_S, so a returning person who was
# re-matched by overlap alone still has their clothes checked before they are followed.
# ---------------------------------------------------------------------------

IDLE, LOCKED, UNCERTAIN, SEARCHING, LOST = "idle", "locked", "uncertain", "searching", "lost"

# Locking. These were not fitted to the test clip.
MIN_LOCK_HEIGHT = 0.30    # a person must fill this fraction of the frame height to be locked
AMBIGUITY_RATIO = 0.8     # refuse to lock when the runner-up scores this close to the best
LOCK_MIN_HITS = 5         # detections before a person can be locked (about 0.3 s at 15 fps)
CLEAR_OVERLAP = 0.1       # to lock, or to learn their look, nobody may overlap the person
#                           more than this (a raised arm reaching a neighbour's box is ~0.1)

# Waiting. Most hidden-behind-someone gaps are well under a second, but in a corridor
# someone can stay hidden for a few seconds; the clothes check makes a longer wait safe.
LOST_TIMEOUT_S = 3.0

# Continuity. Distances are in target heights, so they scale with distance from the camera.
FIT_DISTANCE = 0.75       # a returning person may be this far from where the target was
SEARCH_SPREAD = 0.5       # plus this much per second of absence (they may have walked)
FIT_SIZE_RATIO = 1.6      # and their height may differ from the target's by this factor

# Clearance.
COMPARABLE_HEIGHT = 0.5   # people smaller than this (relative to the target) are far behind
CROWD_OVERLAP = 0.2       # side-to-side overlap (of the narrower box) that voids the ID
NEAR_GAP = 0.25           # a neighbour this close (target heights) who vanishes may have
#                           merged with the target's box

# Appearance. Values from the test clip at 640x360 (docs/results.md): the target scored
# 0.75-1.00 against its samples, the other person 0.16-0.65. Re-check on more clips.
MATCH_MIN = 0.75          # least similarity to accept someone as the target again
VERIFY_MIN = 0.6          # least similarity for the locked target to stay trusted
MATCH_MARGIN = 0.15       # the best match must beat everyone else by this much
# Updates in a row below VERIFY_MIN before the lock is doubted. Each one already stops the
# follower ("checking clothes"), so a longer limit only keeps the lock through a colour dip
# instead of dropping to "uncertain", which needs a 0.75 match to recover. Was 2 (0.15 s
# at the Pi's 13 Hz) until moving made the D456's colours dip; 5 is about 0.4 s there. The
# test clip scores the same at 2 to 8, so this is a reasoned value, not a measured one.
MISMATCH_LIMIT = 5
CONFIRM_S = 0.1           # a returning person must stay the clear best this long
GALLERY_SIZE = 8          # appearance samples kept: the one from the lock, plus recent ones
GALLERY_INTERVAL_S = 0.5  # at most one new sample per this many seconds

# horizontal_rate: how fast the person moves across the picture, in offset units per second
# (+ = toward the right edge), from the tracker's Kalman state; None when not known.
FollowTarget = namedtuple("FollowTarget",
                          "valid state horizontal_error height_fraction track_id horizontal_rate",
                          defaults=(None,))


def lock_score(track, frame_shape):
    """Bigger (nearer) and more central scores higher: height fraction times centredness."""
    height, width = frame_shape[:2]
    centredness = 1 - abs(track.centre[0] - width / 2) / (width / 2)
    return (track.box[3] / height) * max(centredness, 0.0)


def horizontal_overlap(a, b):
    """Side-to-side overlap of two boxes as a fraction of the narrower one; 0 if they do
    not overlap vertically at all."""
    if min(a[1] + a[3], b[1] + b[3]) <= max(a[1], b[1]):
        return 0.0
    overlap = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    return max(overlap, 0.0) / max(min(a[2], b[2]), 1.0)


def horizontal_gap(a, b):
    """Pixels between two boxes side to side; negative when they overlap."""
    return max(b[0] - (a[0] + a[2]), a[0] - (b[0] + b[2]))


def follow_target(lock, target, frame_shape):
    """What a follower may act on. Anything but a verified target means stop.

    horizontal_error follows the face follower (outer_loop_check.follow_request): -1 at the
    left edge, 0 in the centre, +1 at the right. height_fraction is only a rough nearness
    cue; on the D456 it should be replaced by the median depth over the torso.
    """
    if lock.state != LOCKED or target is None:
        return FollowTarget(False, lock.state, None, None, None)
    height, width = frame_shape[:2]
    velocity = getattr(target, "velocity", None)
    rate = None if velocity is None else float(velocity[0] / (width / 2))
    return FollowTarget(True, LOCKED, float((target.centre[0] - width / 2) / (width / 2)),
                        float(target.box[3] / height), target.id, rate)


class TargetLock:
    def __init__(self):
        self.release()

    def release(self):
        self.state = IDLE
        self.message = "no target"
        self.score = None                  # clothes match of the locked target, last frame
        self.target_id = None
        self._gallery = []                 # appearance samples; the first is from the lock
        self._last_sample = None
        self._box = self._centre = self._velocity = None
        self._reference_height = None      # last height not cut off by a side of the frame
        self._last_seen = None             # last time the target was verified
        self._frame_shape = None
        self._neighbours = set()
        self._mismatches = 0
        self._candidate = None             # (track id, first time, updates) while confirming
        self._reason = ""                  # why the lock is uncertain or searching

    def request_lock(self, tracks, frame, now):
        """Lock the best candidate. Returns True if a target was chosen.

        A refused request leaves any current lock as it was."""
        height = frame.shape[0]
        scored = sorted(
            ((lock_score(t, frame.shape), t.id, t) for t in tracks
             if t.box[3] >= MIN_LOCK_HEIGHT * height),
            key=lambda item: item[:2], reverse=True)
        scored = [item for item in scored if item[0] > 0]
        if not scored:
            self.message = "nobody close enough to lock"
            return False
        if len(scored) > 1 and scored[1][0] >= AMBIGUITY_RATIO * scored[0][0]:
            self.message = "ambiguous - two people look alike, one should stand clear"
            return False
        chosen = scored[0][2]
        if chosen.hits < LOCK_MIN_HITS:
            self.message = "hold still - not detected steadily yet"
            return False
        if self._crowded(chosen, tracks, CLEAR_OVERLAP):
            self.message = "someone is too close - step apart, then lock"
            return False
        signature = appearance(frame, chosen.box)
        if signature is None:
            self.message = "too small to recognise"
            return False
        self.release()
        self._gallery, self._last_sample = [signature], now
        self._frame_shape = frame.shape
        self._reference_height = float(chosen.box[3])
        self._follow(chosen, tracks, now)
        return True

    def update(self, tracks, frame, now):
        """Advance the state with this frame's tracks. Returns the target's track only while
        it is verified, otherwise None (stop)."""
        if self.state in (IDLE, LOST):
            return None
        self._frame_shape = frame.shape
        signatures = {}

        def signature(track):
            if track.id not in signatures:
                signatures[track.id] = appearance(frame, track.box)
            return signatures[track.id]

        target = next((t for t in tracks if t.id == self.target_id), None)
        if self.state == LOCKED:
            doubt = self._doubt(target, tracks, signature)
            if doubt is None:
                self._follow(target, tracks, now)
                self._learn(target, tracks, signature, now)
                return target
            self.state, self._reason = doubt
            self.message = f"{self.state} - {self._reason}"
            if self.state == LOCKED:       # one odd-looking frame: stop for it, keep the lock
                return None
            self._neighbours = set()

        gone_for = now - self._last_seen
        if gone_for > LOST_TIMEOUT_S:
            self.release()
            self.state = LOST
            self.message = "lost - lock again"
            return None
        found = self._reacquire(tracks, signature, now, gone_for)
        if found is not None:
            self._follow(found, tracks, now)
        return found

    def _follow(self, track, tracks, now):
        self.state = LOCKED
        self.message = f"locked #{track.id}"
        self.target_id = track.id
        self._box = track.box.copy()
        self._centre = track.centre.copy()
        self._velocity = track.velocity.copy()
        self._last_seen = now
        self._mismatches = 0
        self._candidate = None
        if not touches_edges(track.box, self._frame_shape)[0]:
            self._reference_height = float(track.box[3])
        self._neighbours = {t.id for t in self._comparable(track, tracks)
                            if horizontal_gap(track.box, t.box) < NEAR_GAP * track.box[3]}

    def _doubt(self, target, tracks, signature):
        """None while the locked target can be trusted, else the new (state, reason)."""
        if target is None:
            return SEARCHING, "out of sight"
        if self._neighbours - {t.id for t in tracks}:
            return UNCERTAIN, "someone merged with the target"
        if self._crowded(target, tracks, CROWD_OVERLAP):
            return UNCERTAIN, "someone overlaps the target"
        sig = signature(target)
        self.score = None if sig is None else self._score(sig)
        if self.score is not None and self.score < VERIFY_MIN:
            self._mismatches += 1
            if self._mismatches >= MISMATCH_LIMIT:
                return UNCERTAIN, "clothes no longer match"
            return LOCKED, "checking clothes"
        self._mismatches = 0
        return None

    def _reacquire(self, tracks, signature, now, gone_for):
        """The visible person who clearly matches the target, once confirmed, else None."""
        ranked = []
        for track in tracks:
            sig = signature(track) if self._size_fits(track) else None
            if sig is not None:
                ranked.append((self._score(sig), track))
        ranked.sort(key=lambda item: item[0], reverse=True)

        best = None
        if ranked:
            best_score, track = ranked[0]
            runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
            reach = (FIT_DISTANCE + SEARCH_SPREAD * gone_for) * self._reference_height
            if (best_score >= MATCH_MIN and best_score - runner_up >= MATCH_MARGIN
                    and self._near(track, gone_for, reach)
                    and not self._crowded(track, tracks, CROWD_OVERLAP)):
                best = track
            elif best_score >= MATCH_MIN and best_score - runner_up < MATCH_MARGIN:
                self._candidate = None
                self.message = f"{self.state} {gone_for:.1f} s - several people match"
                return None
        if best is None:
            self._candidate = None
            self.message = f"{self.state} {gone_for:.1f} s - {self._reason}"
            return None

        if self._candidate is None or self._candidate[0] != best.id:
            self._candidate = (best.id, now, 1)
        else:
            self._candidate = (best.id, self._candidate[1], self._candidate[2] + 1)
        _, since, updates = self._candidate
        if updates >= 2 and now - since >= CONFIRM_S:
            return best
        self.message = f"{self.state} - {self._reason}, checking #{best.id}"
        return None

    def _learn(self, target, tracks, signature, now):
        """Add an appearance sample while the target is verified, alone and fully in view."""
        if now - self._last_sample < GALLERY_INTERVAL_S:
            return
        sides, top, _ = touches_edges(target.box, self._frame_shape)
        if sides or top or self._crowded(target, tracks, CLEAR_OVERLAP):
            return
        sig = signature(target)
        if sig is None or self._score(sig) < MATCH_MIN:
            return
        self._gallery = self._gallery[:1] + (self._gallery[1:] + [sig])[-(GALLERY_SIZE - 1):]
        self._last_sample = now

    def _score(self, signature):
        return max(similarity(signature, sample) for sample in self._gallery)

    def _comparable(self, track, tracks):
        """Other people big enough to be confused with this one (not far behind them)."""
        return [t for t in tracks
                if t.id != track.id and t.box[3] >= COMPARABLE_HEIGHT * track.box[3]]

    def _crowded(self, track, tracks, limit):
        return any(horizontal_overlap(track.box, t.box) > limit
                   for t in self._comparable(track, tracks))

    def _size_fits(self, track):
        """Similar height to the target's last full-size height. Cut-off boxes are not
        judged by size: their height says little about the person."""
        sides, top, bottom = touches_edges(track.box, self._frame_shape)
        if sides or (top and bottom):
            return True
        ratio = track.box[3] / self._reference_height
        return 1 / FIT_SIZE_RATIO <= ratio <= FIT_SIZE_RATIO

    def _near(self, track, gone_for, reach):
        """Near where the motion would have taken the target, or where it was last seen
        (someone who left through a frame edge usually returns at the same edge)."""
        along_motion = self._centre + self._velocity * gone_for
        distance = min(math.hypot(*(track.centre - along_motion)),
                       math.hypot(*(track.centre - self._centre)))
        return distance <= reach
