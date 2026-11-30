#!/usr/bin/env python3
"""Bench check for the outer loop: the (v, omega) the MCU would request.

Mirrors the gains, dead zones, gates and limits in mcu_follow/mcu_follow.ino, so
a reading here is what the firmware would compute from the same frame. Nothing is
sent over serial and no existing file is modified -- this is a camera, sign and
timing check you can run before a single motor is wired.

On the Pi over SSH, with no display:
    ./venv/bin/python outer_loop_check.py --realsense --no-display --csv run1.csv

With the monitor attached:
    ./venv/bin/python outer_loop_check.py --realsense
"""

import argparse
import csv
import math
import statistics
import sys
from collections import deque
from contextlib import ExitStack
from time import monotonic

import cv2

from .depth_camera import MAX_DEPTH_M, MIN_DEPTH_M, TARGET_DISTANCE_M, RealSenseCamera, face_distance
from .webcam_track import CONFIDENCE_THRESHOLD, MAX_FRAME_TIME_S, MODEL_PATH, select_target

# Mirrored from mcu_follow/mcu_follow.ino. Change them together or this bench lies.
TURN_KP = 0.8
DIST_KP = 0.3
TURN_DEAD_ZONE = 0.05
DISTANCE_DEAD_ZONE_M = 0.15
MAX_FORWARD_FACE_ERROR = 0.2
MAX_LINEAR_MPS = 0.2
MAX_ANGULAR_RADPS = 0.6
# The MCU stops driving after this long without an accepted packet.
WATCHDOG_S = 0.3

WINDOW_TITLE = "outer loop check"
PRINT_INTERVAL_S = 0.5
CSV_COLUMNS = ("t_s", "dt_ms", "frame_ms", "face", "center_px_x", "center_px_y",
               "horizontal_error", "distance_m", "distance_error_m", "v_mps", "w_radps", "reason")


def clamp(value, low, high):
    return max(low, min(value, high))


def follow_request(horizontal_error, distance_m, target_m, depth_mode, fresh,
                   turn_kp=TURN_KP, dead_zone=TURN_DEAD_ZONE, max_omega=MAX_ANGULAR_RADPS,
                   dist_kp=DIST_KP, max_v=MAX_LINEAR_MPS,
                   distance_dead_zone=DISTANCE_DEAD_ZONE_M):
    """Return (v, omega, reason) as the firmware's outer loop would compute them.

    The MCU's turn and distance PIDs are P-only -- TURN_KI/KD and DIST_KI/KD are
    all zero -- so proportional terms reproduce them exactly. Revisit this if
    anyone enables I or D on the MCU, because then dt starts to matter.
    """
    if not fresh:
        return 0.0, 0.0, "stale frame"
    if horizontal_error is None:
        return 0.0, 0.0, "no face"
    # In RealSense mode the firmware treats missing depth as a full stop, turning
    # included. Mirrored here so the bench never looks better than the robot will.
    if depth_mode and distance_m is None:
        return 0.0, 0.0, "invalid depth"

    if abs(horizontal_error) <= dead_zone:
        omega = 0.0
    else:
        # Measure from the EDGE of the dead zone, not from centre. Measuring
        # from centre makes the output jump straight to turn_kp * dead_zone the
        # instant the error leaves the band -- a step change exactly where
        # smoothness matters most, which reads as a twitch around centre.
        excess = math.copysign(abs(horizontal_error) - dead_zone, horizontal_error)
        # Positive image error = face to the right. Positive omega turns left
        # (REP-103), hence the minus sign.
        omega = clamp(-turn_kp * excess, -max_omega, max_omega)

    if not depth_mode:
        return 0.0, omega, "turn only (webcam)"
    distance_error = distance_m - target_m
    if distance_error <= distance_dead_zone:
        return 0.0, omega, "close enough"
    if abs(horizontal_error) > MAX_FORWARD_FACE_ERROR:
        return 0.0, omega, "turning first"
    # From the edge of the dead zone again, so approach speed eases up from
    # zero rather than stepping to dist_kp * dead_zone at the boundary.
    return clamp(dist_kp * (distance_error - distance_dead_zone), 0.0, max_v), omega, "following"


def read_camera(camera, use_realsense):
    """Colour frame plus optional metric depth; fail rather than reuse old data."""
    if use_realsense:
        return camera.read()
    success, frame = camera.read()
    if not success or frame is None:
        raise RuntimeError("Cannot read a frame from the webcam.")
    return frame, None


def warm_up(camera, use_realsense, deadline_s=10.0, stable_reads=5):
    """Read until the stream settles, absorbing two D456 startup quirks.

    depth_camera.RealSenseCamera.read() waits only 500 ms, but the first frame
    takes about 700 ms. It also raises on a repeated frame number, and the depth
    stream repeats its number and then restarts counting over the first few
    frames (color#0/depth#6, color#6/depth#6, ..., color#9/depth#0). Both are
    transient, so require several consecutive clean reads before trusting the
    stream. This also keeps startup out of the measured loop rate.
    """
    if not use_realsense:
        return
    deadline = monotonic() + deadline_s
    clean = 0
    failure = None
    while monotonic() < deadline:
        try:
            camera.read()
        except RuntimeError as exc:
            failure, clean = exc, 0
            continue
        clean += 1
        if clean >= stable_reads:
            return
    raise RuntimeError(f"Camera did not settle within {deadline_s:.0f} s: {failure}")


def face_centre(target):
    """Centre of the selected box in pixels, or (None, None) without a face."""
    if target is None:
        return None, None
    x, y, width, height = map(float, target[:4])
    return round(x + width / 2, 1), round(y + height / 2, 1)


def draw_overlay(frame, faces, target, v, omega, reason, rate_hz):
    """Boxes, the selected centre, a turn arrow, and the numbers being checked."""
    if faces is not None:
        for face in faces:
            x, y, width, height = map(int, face[:4])
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
    height, width = frame.shape[:2]
    cv2.line(frame, (width // 2, 0), (width // 2, height), (90, 90, 90), 1)
    centre_x, centre_y = face_centre(target)
    if centre_x is not None:
        cv2.circle(frame, (round(centre_x), round(centre_y)), 4, (0, 0, 255), -1)
    if omega:
        # The arrow points the way the robot would rotate: positive omega = left.
        base_x, base_y = width // 2, height - 30
        tip_x = round(base_x - omega / MAX_ANGULAR_RADPS * (width // 3))
        cv2.arrowedLine(frame, (base_x, base_y), (tip_x, base_y), (0, 200, 255), 3)
    labels = [f"v = {v:+.3f} m/s   w = {omega:+.3f} rad/s", f"{reason}  |  {rate_hz:.1f} Hz"]
    for row, label in enumerate(labels):
        position = (10, 26 + row * 28)
        cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def report(intervals, frames, faces_seen, depth_seen, depth_frames):
    """The numbers worth writing into the progress report."""
    print("\n--- summary ---", file=sys.stderr)
    print(f"frames: {frames}", file=sys.stderr)
    if intervals:
        ordered = sorted(intervals)
        mean_dt = statistics.fmean(intervals)
        p95 = ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)]
        print(f"loop rate: {1 / mean_dt:.1f} Hz mean  (dt mean {mean_dt * 1000:.0f} ms, "
              f"p95 {p95 * 1000:.0f} ms, worst {ordered[-1] * 1000:.0f} ms)", file=sys.stderr)
        stalls = sum(1 for value in intervals if value > WATCHDOG_S)
        print(f"gaps over the {WATCHDOG_S * 1000:.0f} ms MCU watchdog: {stalls}", file=sys.stderr)
    if frames:
        print(f"face detected: {faces_seen / frames:.0%} of frames", file=sys.stderr)
    if depth_frames:
        print(f"depth valid when a face was found: {depth_seen / depth_frames:.0%}", file=sys.stderr)


def main(use_realsense, target_distance, no_display, csv_path):
    detector = cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (320, 320), CONFIDENCE_THRESHOLD)
    started = monotonic()
    previous = None
    intervals = deque(maxlen=50000)
    frames = faces_seen = depth_seen = depth_frames = 0
    last_print = float("-inf")
    input_size = None

    with ExitStack() as resources:
        camera = RealSenseCamera() if use_realsense else cv2.VideoCapture(0)
        resources.callback(camera.release)
        if not use_realsense and not camera.isOpened():
            raise RuntimeError("Cannot open webcam. Check camera permissions.")
        if not no_display:
            resources.callback(cv2.destroyAllWindows)
        writer = None
        if csv_path:
            handle = resources.enter_context(open(csv_path, "w", newline="", encoding="utf-8"))
            writer = csv.writer(handle)
            writer.writerow(CSV_COLUMNS)
        warm_up(camera, use_realsense)
        print(f"{'realsense' if use_realsense else 'webcam'} mode, target {target_distance:.2f} m. "
              f"{'Ctrl-C' if no_display else 'Q'} to stop.", file=sys.stderr)

        try:
            while True:
                frame_started = monotonic()
                frame, depth_m = read_camera(camera, use_realsense)
                height, width = frame.shape[:2]
                if input_size != (width, height):
                    input_size = (width, height)
                    detector.setInputSize(input_size)
                _, faces = detector.detect(frame)
                target, horizontal_error = select_target(faces, width)
                distance_m = face_distance(depth_m, target)

                now = monotonic()
                frame_time = now - frame_started
                dt = None if previous is None else now - previous
                previous = now
                if dt is not None:
                    intervals.append(dt)
                frames += 1
                if target is not None:
                    faces_seen += 1
                    if use_realsense:
                        depth_frames += 1
                        depth_seen += distance_m is not None

                v, omega, reason = follow_request(
                    horizontal_error, distance_m, target_distance, use_realsense,
                    frame_time <= MAX_FRAME_TIME_S,
                )
                centre_x, centre_y = face_centre(target)
                distance_error = None if distance_m is None else round(distance_m - target_distance, 4)
                if writer is not None:
                    writer.writerow((
                        round(now - started, 4), "" if dt is None else round(dt * 1000, 1),
                        round(frame_time * 1000, 1), int(target is not None),
                        "" if centre_x is None else centre_x, "" if centre_y is None else centre_y,
                        "" if horizontal_error is None else round(horizontal_error, 5),
                        "" if distance_m is None else round(distance_m, 4),
                        "" if distance_error is None else distance_error,
                        round(v, 4), round(omega, 4), reason,
                    ))

                rate_hz = 0.0 if not intervals else 1 / statistics.fmean(intervals)
                if no_display:
                    if now - last_print > PRINT_INTERVAL_S:
                        last_print = now
                        error_text = "   none" if horizontal_error is None else f"{horizontal_error:+.3f}"
                        distance_text = "    n/a" if distance_m is None else f"{distance_m:6.2f}"
                        print(f"err {error_text}  dist {distance_text} m  "
                              f"v {v:+.3f}  w {omega:+.3f}  {rate_hz:4.1f} Hz  {reason}", flush=True)
                else:
                    draw_overlay(frame, faces, target, v, omega, reason, rate_hz)
                    cv2.imshow(WINDOW_TITLE, frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                        break
                    if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        break
        except KeyboardInterrupt:
            # Expected way to stop --no-display; the summary below is the point.
            print(file=sys.stderr)

    report(intervals, frames, faces_seen, depth_seen, depth_frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Print the (v, omega) the MCU would request. Sends nothing to any port.")
    parser.add_argument("--realsense", action="store_true", help="RealSense colour + aligned depth.")
    parser.add_argument("--distance", type=float, default=TARGET_DISTANCE_M,
                        help="Following distance in metres.")
    parser.add_argument("--no-display", action="store_true", help="Print only; for SSH with no display.")
    parser.add_argument("--csv", default=None, help="Also log every frame to this CSV file.")
    args = parser.parse_args()
    if not math.isfinite(args.distance) or not MIN_DEPTH_M <= args.distance <= MAX_DEPTH_M:
        parser.error(f"--distance must be between {MIN_DEPTH_M} and {MAX_DEPTH_M} metres")
    try:
        main(args.realsense, args.distance, args.no_display, args.csv)
    except ImportError as exc:
        raise SystemExit(f"Missing dependency: {exc}. See requirements-realsense.txt for depth.")
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        raise SystemExit(f"Stopped: {exc}")
