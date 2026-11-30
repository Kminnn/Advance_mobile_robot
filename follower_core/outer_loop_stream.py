#!/usr/bin/env python3
"""MJPEG view of the outer loop: overlay, depth, and the (v, omega) request.

Identical computation to outer_loop_check.py -- this adds a browser view so the
camera can be aimed and the numbers watched from a laptop. The depth panel and
the coverage percentage are the aiming aids: if coverage is near zero, the
camera is looking at something closer than its minimum range.

Binds loopback only, so reach it over an SSH tunnel rather than exposing it:

    ssh -N -L 8080:127.0.0.1:8080 palmmy@raspberrypi.local

then open http://localhost:8080/ on the laptop.
"""

import argparse
import math
import statistics
import sys
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic

import cv2
import numpy as np

from .depth_camera import MAX_DEPTH_M, MIN_DEPTH_M, TARGET_DISTANCE_M, RealSenseCamera, face_distance
from .outer_loop_check import (
    MAX_FRAME_TIME_S, draw_overlay, follow_request, read_camera, warm_up,
)
from .webcam_track import CONFIDENCE_THRESHOLD, MODEL_PATH, select_target

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>outer loop - face following</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; background:#111; color:#eee;
         font-family: ui-sans-serif, system-ui, sans-serif;
         display:flex; flex-direction:column; align-items:center; gap:12px; padding:16px; }
  h1 { font-size:16px; font-weight:500; margin:0; letter-spacing:.02em; }
  img { max-width:100%; height:auto; border-radius:8px; border:1px solid #333; }
  p  { font-size:13px; color:#999; margin:0; text-align:center; max-width:70ch; line-height:1.6; }
</style></head>
<body>
  <h1>Outer loop &mdash; what the MCU would be asked to do</h1>
  <img src="/stream.mjpg" alt="live view">
  <p>Left: colour, detected faces, and the turn arrow (it points the way the robot
     would rotate). Right: depth in false colour, blue near and red far.
     <b>Depth coverage</b> in the caption is the aiming aid &mdash; a D456 sees nothing
     closer than about 0.45 m, so point it across the room and stand 1.5&ndash;2.5 m back.
     Nothing is sent to any serial port by this page.</p>
</body></html>
"""


class FrameBuffer:
    """Holds the most recent encoded JPEG, shared between capture and HTTP threads."""

    def __init__(self):
        self._jpeg = None
        self._condition = threading.Condition()
        self._sequence = 0

    def publish(self, jpeg_bytes):
        with self._condition:
            self._jpeg = jpeg_bytes
            self._sequence += 1
            self._condition.notify_all()

    def wait_for_next(self, last_sequence, timeout=5.0):
        with self._condition:
            if not self._condition.wait_for(lambda: self._sequence != last_sequence, timeout=timeout):
                return None, last_sequence
            return self._jpeg, self._sequence


buffer = FrameBuffer()
stop_event = threading.Event()


def capture_loop(args):
    detector = cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (320, 320), CONFIDENCE_THRESHOLD)
    intervals = deque(maxlen=120)
    previous = None
    input_size = None
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), args.quality]
    camera = None

    try:
        camera = RealSenseCamera() if args.realsense else cv2.VideoCapture(0)
        if not args.realsense and not camera.isOpened():
            raise RuntimeError("Cannot open webcam.")
        warm_up(camera, args.realsense)
        print("camera streaming", file=sys.stderr, flush=True)

        while not stop_event.is_set():
            frame_started = monotonic()
            frame, depth_m = read_camera(camera, args.realsense)
            height, width = frame.shape[:2]
            if input_size != (width, height):
                input_size = (width, height)
                detector.setInputSize(input_size)
            _, faces = detector.detect(frame)
            target, horizontal_error = select_target(faces, width)
            distance_m = face_distance(depth_m, target)

            now = monotonic()
            if previous is not None:
                intervals.append(now - previous)
            previous = now
            rate_hz = 0.0 if not intervals else 1 / statistics.fmean(intervals)

            v, omega, reason = follow_request(
                horizontal_error, distance_m, args.distance, args.realsense,
                now - frame_started <= MAX_FRAME_TIME_S,
            )
            if depth_m is None:
                panel = np.zeros_like(frame)
                caption = reason
            else:
                usable = np.isfinite(depth_m) & (depth_m >= MIN_DEPTH_M) & (depth_m <= MAX_DEPTH_M)
                panel = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth_m, alpha=255.0 / MAX_DEPTH_M), cv2.COLORMAP_JET)
                caption = f"{reason}  |  depth {usable.mean():.0%}"
                if distance_m is not None:
                    caption += f"  |  {distance_m:.2f} m"

            draw_overlay(frame, faces, target, v, omega, caption, rate_hz)
            ok, jpeg = cv2.imencode(".jpg", np.hstack((frame, panel)), encode_params)
            if ok:
                buffer.publish(jpeg.tobytes())
    except Exception as exc:                      # Surface the reason, then let main exit.
        print(f"capture stopped: {exc}", file=sys.stderr, flush=True)
    finally:
        stop_event.set()
        if camera is not None:
            camera.release()
        print("camera released", file=sys.stderr, flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):            # keep the console quiet
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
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
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
        self.end_headers()
        sequence = 0
        try:
            while not stop_event.is_set():
                jpeg, sequence = buffer.wait_for_next(sequence)
                if jpeg is None:
                    continue
                self.wfile.write(b"--FRAME\r\n")
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass                                  # viewer closed the tab; normal


def main():
    parser = argparse.ArgumentParser(description="Browser view of the outer loop. Sends nothing to any port.")
    parser.add_argument("--realsense", action="store_true", help="RealSense colour + aligned depth.")
    parser.add_argument("--distance", type=float, default=TARGET_DISTANCE_M, help="Following distance in metres.")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--bind", default="127.0.0.1",
                        help="Default loopback only, reachable through an SSH tunnel.")
    parser.add_argument("--quality", type=int, default=70, help="JPEG quality, 1-100.")
    args = parser.parse_args()
    if not math.isfinite(args.distance) or not MIN_DEPTH_M <= args.distance <= MAX_DEPTH_M:
        parser.error(f"--distance must be between {MIN_DEPTH_M} and {MAX_DEPTH_M} metres")

    worker = threading.Thread(target=capture_loop, args=(args,), daemon=True)
    worker.start()
    # Wait for the first frame rather than a fixed sleep, so a camera failure
    # reports its own reason instead of a generic timeout.
    jpeg, _ = buffer.wait_for_next(0, timeout=20.0)
    if jpeg is None or stop_event.is_set():
        raise SystemExit("camera failed to start")

    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    server.daemon_threads = True
    print(f"serving on http://{args.bind}:{args.port}/  (Ctrl-C to stop)", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.shutdown()


if __name__ == "__main__":
    main()
