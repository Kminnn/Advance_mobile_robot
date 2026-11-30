"""ROS 2 adapter for the Pi's face-following controller."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from threading import Thread
from time import monotonic, sleep

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from realsense2_camera_msgs.msg import RGBD
from sensor_msgs.msg import Image
import serial
from command_view import CommandView
from follower_core import face_follow as legacy
from follower_core.depth_camera import MAX_DEPTH_M, MIN_DEPTH_M, TARGET_DISTANCE_M, face_distance
from follower_core.outer_loop_check import draw_overlay, follow_request
from follower_core.webcam_track import CONFIDENCE_THRESHOLD, select_target

ROOT = Path(__file__).resolve().parent


def detector():
    model = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
    return cv2.FaceDetectorYN.create(str(model), "", (640, 480), CONFIDENCE_THRESHOLD)


class Follower(Node):
    def __init__(self, args):
        super().__init__("face_follow")
        self.args = args
        self.detector = detector()
        self.bridge = CvBridge()
        self.previous_stamp = -1
        self.last_frame = self.last_preview = 0.0
        self.preview = self.create_publisher(Image, "~/overlay", 1)
        self.command_view = CommandView(self)
        self.create_subscription(RGBD, "/camera/camera/rgbd", self.on_frame, qos_profile_sensor_data)

    def on_frame(self, pair):
        stamp = pair.header.stamp
        stamp_ns = stamp.sec * 10**9 + stamp.nanosec
        now = monotonic()
        age = (self.get_clock().now().nanoseconds - stamp_ns) * 1e-9
        if stamp_ns <= self.previous_stamp or not 0 <= age < legacy.VISION_TIMEOUT_S:
            return
        self.previous_stamp = stamp_ns
        frame = self.bridge.imgmsg_to_cv2(pair.rgb, "bgr8").copy()
        if pair.depth.encoding != "16UC1" or frame.shape[:2] != (pair.depth.height, pair.depth.width):
            raise ValueError("Expected millimetre depth aligned to the color image")
        depth = self.bridge.imgmsg_to_cv2(pair.depth, "passthrough").astype(np.float32) * 0.001
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        target, error = select_target(faces, width)
        distance = face_distance(depth, target)
        captured = now - age
        v, w, reason = follow_request(
            error, distance, self.args.distance, True,
            monotonic() - captured < legacy.VISION_TIMEOUT_S,
            turn_kp=0.8, dead_zone=0.15, max_omega=0.35, dist_kp=0.15, max_v=0.10,
            distance_dead_zone=0.15,
        )
        if self.args.turn_only and v:
            v, reason = 0.0, "turn only"
        # The legacy heartbeat uses a monotonic timestamp. Preserve the actual
        # capture age so queued frames cannot extend its driving deadline.
        with legacy.shared.lock:
            legacy.shared.v, legacy.shared.omega = v, w
            legacy.shared.reason, legacy.shared.stamp = reason, captured
        self.command_view.publish(v, w, legacy.VISION_TIMEOUT_S - (monotonic() - captured))

        rate = 1.0 / (now - self.last_frame) if self.last_frame else 0.0
        self.last_frame = now
        if now - self.last_preview >= 0.125 and self.preview.get_subscription_count():
            self.last_preview = now
            mode = "ARMED" if self.args.arm else "preview"
            draw_overlay(frame, faces, target, v, w, f"{reason} | {mode}", rate)
            small = cv2.resize(frame, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
            image = self.bridge.cv2_to_imgmsg(small, "bgr8")
            image.header = pair.rgb.header
            self.preview.publish(image)


def stop_link(link):
    for _ in range(3):
        try:
            link.write(b"V 0.000 0.000\n")
            link.flush()
        except OSError:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--turn-only", action="store_true")
    parser.add_argument("--no-serial", action="store_true")
    parser.add_argument("--port")
    parser.add_argument("--distance", type=float, default=TARGET_DISTANCE_M)
    parser.add_argument("--check", action="store_true", help="Test imports and YuNet without hardware")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    if not MIN_DEPTH_M <= args.distance <= MAX_DEPTH_M:
        parser.error("following distance outside supported range")
    if args.check:
        detector().detect(np.zeros((480, 640, 3), dtype=np.uint8))
        print("ROS imports and YuNet inference passed")
        return

    with ExitStack() as cleanup:
        rclpy.init()
        cleanup.callback(rclpy.try_shutdown)
        node = Follower(args)
        cleanup.callback(node.destroy_node)
        link = None
        if args.arm and not args.no_serial:
            link = cleanup.enter_context(serial.Serial(legacy.find_port(args.port), 115200,
                                                       timeout=0, write_timeout=0.1))
            cleanup.callback(stop_link, link)
            for setting in ("CFG MINTURN 35", "CFG MINDRIVE 115", "CFG MAX 170"):
                link.write((setting + "\n").encode("ascii"))
                link.flush()
                sleep(0.15)
            link.reset_input_buffer()
        worker = Thread(target=legacy.control_loop, args=(link, args.arm, args.turn_only))
        worker.start()
        try:
            while rclpy.ok() and worker.is_alive():
                rclpy.spin_once(node, timeout_sec=0.1)
            if rclpy.ok() and not worker.is_alive():
                raise RuntimeError("MCU heartbeat stopped")
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            legacy.stop_event.set()
            worker.join()


if __name__ == "__main__":
    main()
