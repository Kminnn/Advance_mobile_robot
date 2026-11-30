"""Measure face position/depth and send errors to the MCU for movement control."""

import argparse
import math
import sys
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import cv2

from .depth_camera import (
    MAX_DEPTH_M, MIN_DEPTH_M, TARGET_DISTANCE_M,
    RealSenseCamera, face_distance,
)
from .mcu_link import MCUOutput

# Camera selection: "webcam" for testing, "realsense" for color + depth.
CAMERA_SOURCE = "webcam"
CAMERA_INDEX = 0

# Face detection
CONFIDENCE_THRESHOLD = 0.8
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"

# USB serial: leave PORT as None to preview JSON without connecting to hardware.
SERIAL_PORT = None  # Example: "COM3" on Windows, "/dev/ttyACM0" on Linux.
BAUD_RATE = 115200  # Configure the MCU to match.
SEND_RATE_HZ = 10

# Measurement processing budget
MAX_FRAME_TIME_S = 0.5
WINDOW_TITLE = "YuNet face detection"


def measurement_data(seq, camera_source, target, horizontal_error, distance_m,
                     target_distance, elapsed_s, frame_time_s, active=True):
    """Package observations only: no steering, PID, or motor-speed calculations."""
    detected = active and target is not None
    horizontal_error = horizontal_error if detected else None
    distance_m = distance_m if detected and camera_source == "realsense" else None
    return {
        "seq": seq,
        "camera": camera_source,
        "active": active,
        "face_detected": detected,
        "bbox_px": [round(float(value), 1) for value in target[:4]] if detected else None,
        "confidence": round(float(target[-1]), 4) if detected else None,
        "horizontal_error": round(horizontal_error, 5) if horizontal_error is not None else None,
        "distance_m": round(distance_m, 4) if distance_m is not None else None,
        "target_distance_m": target_distance,
        "distance_error_m": round(distance_m - target_distance, 4) if distance_m is not None else None,
        "depth_valid": distance_m is not None,
        "sample_time_ms": round(elapsed_s * 1000),
        "frame_time_ms": round(frame_time_s * 1000, 1),
        "fresh": active and frame_time_s <= MAX_FRAME_TIME_S,
    }


def select_target(faces, image_width):
    """Largest face and signed normalized error; selection can switch people."""
    if faces is None or len(faces) == 0:
        return None, None
    target = max(faces, key=lambda face: float(face[2]) * float(face[3]))
    x, _, width, _ = map(float, target[:4])
    error = (x + width / 2 - image_width / 2) / (image_width / 2)
    return target, error


def draw_overlay(frame, faces, target, labels):
    """Draw boxes, selected face center, and readable text on the original view."""
    if faces is not None:
        for face in faces:
            x, y, width, height = map(int, face[:4])
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
    if target is not None:
        x, y, width, height = map(float, target[:4])
        center = (round(x + width / 2), round(y + height / 2))
        cv2.circle(frame, center, 4, (0, 0, 255), -1)
    if not labels:
        return
    font, scale, padding = cv2.FONT_HERSHEY_SIMPLEX, 0.65, 10
    text_width = max(cv2.getTextSize(label, font, scale, 1)[0][0] for label in labels)
    scale *= min(1.0, max(1, frame.shape[1] - 2 * padding) / max(1, text_width))
    sizes = [cv2.getTextSize(label, font, scale, 1) for label in labels]
    text_height = max(size[0][1] for size in sizes)
    line_height = text_height + max(size[1] for size in sizes) + 8
    panel_width = min(frame.shape[1] - 1, max(size[0][0] for size in sizes) + 2 * padding)
    panel_height = min(frame.shape[0] - 1, len(labels) * line_height + padding)
    cv2.rectangle(frame, (0, 0), (panel_width, panel_height), (0, 0, 0), -1)
    for row, label in enumerate(labels):
        position = (padding, padding + text_height + row * line_height)
        cv2.putText(frame, label, position, font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def read_camera(camera, use_realsense):
    """Return color and optional metric depth, or fail instead of reusing data."""
    if use_realsense:
        return camera.read()
    success, frame = camera.read()
    if not success or frame is None:
        raise RuntimeError("Cannot read a frame from the webcam.")
    return frame, None


def main(use_realsense=None, target_distance=TARGET_DISTANCE_M,
         serial_port=SERIAL_PORT, baud_rate=BAUD_RATE):
    if use_realsense is None:
        if CAMERA_SOURCE not in ("webcam", "realsense"):
            raise ValueError('CAMERA_SOURCE must be "webcam" or "realsense".')
        use_realsense = CAMERA_SOURCE == "realsense"
    detector = cv2.FaceDetectorYN.create(
        str(MODEL_PATH), "", (320, 320), CONFIDENCE_THRESHOLD
    )
    camera_source = "realsense" if use_realsense else "webcam"
    started = monotonic()

    with ExitStack() as resources:
        output = MCUOutput(serial_port, baud_rate, SEND_RATE_HZ)
        resources.callback(output.close)
        try:
            camera = RealSenseCamera() if use_realsense else cv2.VideoCapture(CAMERA_INDEX)
            resources.callback(camera.release)
            resources.callback(cv2.destroyAllWindows)
            if not use_realsense and not camera.isOpened():
                raise RuntimeError("Cannot open webcam. Check camera permissions or CAMERA_INDEX.")
            mode = f"USB serial: {serial_port} at {baud_rate} baud" if serial_port else "JSON preview only"
            print(f"{mode}. Press Q to quit.", file=sys.stderr)
            run_capture(camera, detector, output, use_realsense, target_distance, started)
        finally:
            if not output.failed:
                output.send(measurement_data(
                    output.last_seq + 1, camera_source, None, None, None,
                    target_distance, monotonic() - started, 0, active=False,
                ), force=True)


def run_capture(camera, detector, output, use_realsense, target_distance, started):
    input_size = None
    seq = 0
    camera_source = "realsense" if use_realsense else "webcam"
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
        data = measurement_data(seq, camera_source, target, horizontal_error, distance_m,
                                target_distance, now - started, now - frame_started)
        output.send(data)
        seq += 1

        error_text = "None (no face)" if horizontal_error is None else f"{horizontal_error:+.3f}"
        labels = [f"Horizontal error: {error_text}"]
        if use_realsense:
            distance_text = "unavailable" if distance_m is None else f"{distance_m:.2f} m"
            labels.append(f"Distance: {distance_text} | Target: {target_distance:.2f} m")
        if not data["fresh"]:
            labels.append("Stale measurement")
        draw_overlay(frame, faces, target, labels)
        cv2.imshow(WINDOW_TITLE, frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break
        if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YuNet measurements as JSON for the MCU (no PID).")
    parser.add_argument("--realsense", action="store_true", default=None,
                        help="Override CAMERA_SOURCE to use RealSense color and aligned depth.")
    parser.add_argument("--distance", type=float, default=TARGET_DISTANCE_M, help="Following distance in meters.")
    parser.add_argument("--serial-port", default=SERIAL_PORT, help="USB serial port, e.g. COM3; omitted = JSON preview.")
    parser.add_argument("--baud-rate", type=int, default=BAUD_RATE, help="Must match the MCU firmware.")
    args = parser.parse_args()
    if not math.isfinite(args.distance) or not MIN_DEPTH_M <= args.distance <= MAX_DEPTH_M:
        parser.error(f"--distance must be between {MIN_DEPTH_M} and {MAX_DEPTH_M} meters")
    if args.baud_rate <= 0:
        parser.error("--baud-rate must be positive")
    try:
        main(args.realsense, args.distance, args.serial_port, args.baud_rate)
    except KeyboardInterrupt:
        pass
    except ImportError as exc:
        raise SystemExit(f"Missing dependency: {exc}. Install requirements-mcu.txt for serial or requirements-realsense.txt for depth.")
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        raise SystemExit(f"Tracking ended: {exc}")

