#!/usr/bin/env python3
"""Face following: the vision outer loop drives the MCU.

    camera -> YuNet -> (v, omega) -> "V <v> <omega>" over USB at 20 Hz

Motion is OFF unless --arm is given. Without it everything runs, displays and
logs exactly as it would armed, but what actually reaches the MCU is
"V 0.000 0.000". Run it unarmed first and watch the numbers; arm it only once
they look right and the robot has somewhere safe to move.

    ./venv/bin/python face_follow.py --realsense               # safe, no motion
    ./venv/bin/python face_follow.py --realsense --arm         # drives

Watch it from a laptop through the usual tunnel:

    ssh -N -L 8080:127.0.0.1:8080 palmmy@raspberrypi.local

Three independent things stop the robot: releasing the face (the outer loop
returns zero), this program exiting (it sends stops), and the MCU's own 400 ms
receive watchdog if this program dies or the cable is pulled.
"""

import argparse
import csv
import math
import statistics
import sys
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic, sleep

import cv2
import numpy as np

from .depth_camera import MAX_DEPTH_M, MIN_DEPTH_M, TARGET_DISTANCE_M, RealSenseCamera, face_distance
from .mcu_shell import BOOTSEL_BAUD, find_port
from .outer_loop_check import MAX_FRAME_TIME_S, draw_overlay, follow_request, read_camera, warm_up
from .webcam_track import CONFIDENCE_THRESHOLD, MODEL_PATH, select_target

SEND_HZ = 20.0
# If vision has not produced a frame this recently, command zero. The camera
# runs faster than this; the check is for a stalled or dead capture thread.
VISION_TIMEOUT_S = 0.4

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>face following</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; background:#111; color:#eee;
         font-family: ui-sans-serif, system-ui, sans-serif;
         display:flex; flex-direction:column; align-items:center; gap:12px; padding:16px; }
  h1 { font-size:16px; font-weight:500; margin:0; }
  img { max-width:100%; height:auto; border-radius:8px; border:1px solid #333; }
  p { font-size:13px; color:#999; margin:0; text-align:center; max-width:70ch; line-height:1.6; }
</style></head>
<body>
  <h1>Face following &mdash; what is being sent to the MCU</h1>
  <img src="/stream.mjpg" alt="live view">
  <p>Left: colour, detected faces, and the turn arrow pointing the way the robot
     would rotate. Right: depth, blue near and red far. The caption shows the
     reason the current command was chosen, the depth coverage and the loop rate.</p>
</body></html>
"""


class Shared:
    """Latest vision result, handed from the capture thread to the control loop."""

    def __init__(self):
        self.lock = threading.Lock()
        self.v = 0.0
        self.omega = 0.0
        self.reason = "starting"
        self.stamp = float("-inf")
        self.distance_m = None
        self.horizontal_error = None

    def publish(self, v, omega, reason, distance_m, horizontal_error):
        with self.lock:
            self.v, self.omega, self.reason = v, omega, reason
            self.distance_m, self.horizontal_error = distance_m, horizontal_error
            self.stamp = monotonic()

    def read(self):
        with self.lock:
            return self.v, self.omega, self.reason, self.stamp


class FrameBuffer:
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


shared = Shared()
buffer = FrameBuffer()
stop_event = threading.Event()


def capture_loop(args, writer, writer_lock):
    detector = cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (320, 320), CONFIDENCE_THRESHOLD)
    intervals = deque(maxlen=120)
    previous = None
    input_size = None
    encode = [int(cv2.IMWRITE_JPEG_QUALITY), args.quality]
    camera = None
    started = monotonic()
    # The stream is throttled independently of vision. Two 640x480 panels at
    # 27 Hz is 15-25 Mbps through an SSH tunnel, which a phone hotspot cannot
    # carry, and the viewer stalls. Control must not be slowed to fix a
    # bandwidth problem, so only the publishing rate is reduced.
    last_stream = float("-inf")
    stream_period = 1.0 / args.stream_fps if args.stream_fps > 0 else 0.0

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
                turn_kp=args.turn_kp, dead_zone=args.dead_zone, max_omega=args.max_omega,
                dist_kp=args.dist_kp, max_v=args.max_v,
                distance_dead_zone=args.distance_dead_zone,
            )
            if args.turn_only and v != 0.0:
                v, reason = 0.0, "turn only"
            shared.publish(v, omega, reason, distance_m, horizontal_error)

            if writer is not None:
                with writer_lock:
                    writer.writerow((
                        round(now - started, 4), round(rate_hz, 1),
                        "" if horizontal_error is None else round(horizontal_error, 5),
                        "" if distance_m is None else round(distance_m, 4),
                        round(v, 4), round(omega, 4), reason, int(args.arm),
                    ))

            if args.no_stream or now - last_stream < stream_period:
                continue
            last_stream = now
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
            caption += "  |  ARMED" if args.arm else "  |  safe"
            draw_overlay(frame, faces, target, v, omega, caption, rate_hz)
            montage = np.hstack((frame, panel))
            if args.stream_scale != 1.0:
                montage = cv2.resize(montage, None, fx=args.stream_scale, fy=args.stream_scale,
                                     interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", montage, encode)
            if ok:
                buffer.publish(jpeg.tobytes())
    except Exception as exc:
        print(f"capture stopped: {exc}", file=sys.stderr, flush=True)
    finally:
        stop_event.set()                 # a dead camera must stop the robot
        if camera is not None:
            camera.release()
        print("camera released", file=sys.stderr, flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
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
        self.send_header("Cache-Control", "no-cache, private")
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
            pass


def control_loop(link, armed, turn_only):
    """Fixed 20 Hz. Sends every tick, zeros included: the stream is the heartbeat."""
    period = 1.0 / SEND_HZ
    next_send = monotonic()
    while not stop_event.is_set():
        now = monotonic()
        if now < next_send:
            sleep(min(period, next_send - now))
            continue
        next_send = max(now, next_send + period)
        v, omega, reason, stamp = shared.read()
        if now - stamp > VISION_TIMEOUT_S:
            v = omega = 0.0
            reason = "vision stalled"
        if turn_only:
            # Enforced here as well as in the vision thread: this is the layer
            # that writes to the port, so no forward command can slip past it
            # whatever the outer loop decided.
            v = 0.0
        if not armed:
            v = omega = 0.0
        if link is not None:
            try:
                link.write(f"V {v:.3f} {omega:.3f}\n".encode("ascii"))
                link.flush()
                if link.in_waiting:
                    link.read(link.in_waiting)
            except OSError as exc:
                print(f"\nserial write failed: {exc}", file=sys.stderr, flush=True)
                stop_event.set()
                return
        sys.stdout.write(f"\r  v {v:+.3f}  w {omega:+.3f}  | {reason[:44]:<44}")
        sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--realsense", action="store_true", help="RealSense colour + aligned depth.")
    parser.add_argument("--distance", type=float, default=TARGET_DISTANCE_M, help="Following distance in metres.")
    parser.add_argument("--arm", action="store_true", help="Actually send motion. Without this, zeros are sent.")
    parser.add_argument("--turn-only", action="store_true",
                        help="Never command forward motion: rotate to centre the face and nothing else.")
    parser.add_argument("--turn-kp", type=float, default=0.8,
                        help="Proportional gain on horizontal error, measured from the dead-zone edge.")
    parser.add_argument("--dead-zone", type=float, default=0.15,
                        help="Normalised error inside which it does not turn at all (0.15 = 15%% of half-width).")
    parser.add_argument("--max-omega", type=float, default=0.35, help="Maximum turn rate in rad/s.")
    # Measured by sweeping duty while spinning in place: both wheels turn from
    # PWM 30 up, and the response is near linear to 80. Spinning needs far less
    # duty than driving, so a floor set for driving (115) wiped out the whole
    # proportional band and made every correction a full-rate spin.
    parser.add_argument("--max-v", type=float, default=0.10, help="Maximum approach speed in m/s.")
    parser.add_argument("--dist-kp", type=float, default=0.15,
                        help="Proportional gain on distance error, measured from the dead-zone edge.")
    parser.add_argument("--distance-dead-zone", type=float, default=0.15,
                        help="Metres beyond the target before it starts approaching.")
    parser.add_argument("--min-turn-pwm", type=int, default=35,
                        help="Duty floor for spinning in place. Measured: 30 is the true threshold.")
    parser.add_argument("--min-drive-pwm", type=int, default=115,
                        help="Duty floor for driving forward, a much heavier load than turning.")
    parser.add_argument("--max-pwm", type=int, default=170, help="Duty at full commanded speed.")
    parser.add_argument("--stream-fps", type=float, default=8.0,
                        help="MJPEG frames per second. Far below the vision rate on purpose: the "
                             "stream is the bandwidth hog, the control loop is not.")
    parser.add_argument("--stream-scale", type=float, default=0.6,
                        help="Scale the streamed image. 0.6 is about a third of the pixels.")
    parser.add_argument("--port", default=None, help="Serial device; auto-detected when omitted.")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--no-serial", action="store_true", help="Open no serial port at all.")
    parser.add_argument("--no-stream", action="store_true", help="Skip the MJPEG view.")
    parser.add_argument("--http-port", type=int, default=8080)
    parser.add_argument("--quality", type=int, default=70)
    parser.add_argument("--csv", default=None, help="Log every frame to this file.")
    args = parser.parse_args()
    if not math.isfinite(args.distance) or not MIN_DEPTH_M <= args.distance <= MAX_DEPTH_M:
        parser.error(f"--distance must be between {MIN_DEPTH_M} and {MAX_DEPTH_M} metres")
    if args.baud == BOOTSEL_BAUD:
        parser.error("1200 baud reboots an RP2350 into its bootloader.")

    link = None
    if not args.no_serial:
        import serial
        link = serial.Serial(find_port(args.port), args.baud, timeout=0)
        # Push the duty envelope to the MCU rather than relying on whatever was
        # compiled in: the firmware keeps it in RAM, so it would otherwise
        # revert on every MCU reset and silently change how the robot feels.
        for setting in (f"CFG MINTURN {args.min_turn_pwm}",
                        f"CFG MINDRIVE {args.min_drive_pwm}",
                        f"CFG MAX {args.max_pwm}"):
            link.write((setting + "\n").encode("ascii"))
            link.flush()
            sleep(0.15)
        link.reset_input_buffer()
        print(f"MCU duty: turn floor {args.min_turn_pwm}, drive floor "
              f"{args.min_drive_pwm}, ceiling {args.max_pwm}", file=sys.stderr)

    handle = writer = None
    writer_lock = threading.Lock()
    if args.csv:
        handle = open(args.csv, "w", newline="", encoding="utf-8")
        writer = csv.writer(handle)
        writer.writerow(("t_s", "rate_hz", "horizontal_error", "distance_m",
                         "v_mps", "w_radps", "reason", "armed"))

    if args.arm:
        motion = "turn in place only" if args.turn_only else "drive and turn"
        print(f"\n  *** ARMED: the robot will {motion}. Ctrl-C stops it. ***\n", file=sys.stderr)
    else:
        print("\n  safe mode: computing and displaying only, zeros are sent.\n"
              "  add --arm when you want it to drive.\n", file=sys.stderr)

    worker = threading.Thread(target=capture_loop, args=(args, writer, writer_lock), daemon=True)
    worker.start()
    # Wait for the first vision result, not the first JPEG: with --no-stream no
    # JPEG is ever produced. A camera failure sets stop_event and reports its
    # own reason, which beats stalling here for the whole timeout.
    deadline = monotonic() + 20.0
    while not stop_event.is_set() and shared.read()[3] == float("-inf") and monotonic() < deadline:
        sleep(0.1)
    if shared.read()[3] == float("-inf"):
        stop_event.set()
    server = None
    try:
        if not args.no_stream and not stop_event.is_set():
            server = ThreadingHTTPServer(("127.0.0.1", args.http_port), Handler)
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print(f"view: http://127.0.0.1:{args.http_port}/", file=sys.stderr, flush=True)
        if stop_event.is_set():
            raise SystemExit("camera failed to start")
        control_loop(link, args.arm, args.turn_only)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        # Let the capture thread finish its iteration and release the camera.
        # Without this, the interpreter kills it mid-call inside OpenCV and the
        # C++ runtime aborts with "terminate called without an active exception".
        worker.join(timeout=3.0)
        if server is not None:
            server.shutdown()
        if link is not None:
            # Three stops, because the one that matters is the one that arrives.
            for _ in range(3):
                try:
                    link.write(b"V 0.000 0.000\n")
                    link.flush()
                except OSError:
                    break
            link.close()
        if handle is not None:
            handle.close()
        print("\nstopped", file=sys.stderr)


if __name__ == "__main__":
    main()
