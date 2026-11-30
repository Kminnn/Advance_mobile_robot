#!/usr/bin/env python3
"""ROS-native human follower using the robot's original tracking and pilot."""
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
import math
from pathlib import Path
import socket
import sys
import threading
from time import monotonic

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from realsense2_camera_msgs.msg import RGBD
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger

from command_view import CommandView
from hailo_detector import HailoDetector
from follower_core import human_follow as original
from follower_core.human_drive import VISION_TIMEOUT_S


class FrameInbox:
    """Keep only the latest synchronized RGB-D sample while inference is running."""
    def __init__(self, clock):
        self.condition = threading.Condition()
        self.latest = None
        self.clock = clock

    def put(self, msg):
        with self.condition:
            self.latest = msg
            self.condition.notify()

    def take(self):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.latest is not None or original.stop_event.is_set(), timeout=0.6)
            if original.stop_event.is_set():
                raise KeyboardInterrupt
            if not ready:
                raise RuntimeError("Waiting for /camera/camera/rgbd")
            msg, self.latest = self.latest, None
        return msg


class RosCamera:
    """The aligned, metric camera interface expected by the original capture loop."""
    def __init__(self, inbox, bridge):
        self.inbox, self.bridge = inbox, bridge
        self.intrinsics = self.focal_px = None
        self.last_ns = -1

    def read(self):
        msg = self.inbox.take()
        self.header = msg.rgb.header
        stamp = msg.header.stamp
        stamp_ns = stamp.sec * 10**9 + stamp.nanosec
        age = (self.inbox.clock().nanoseconds - stamp_ns) * 1e-9
        if stamp_ns <= self.last_ns or not 0 <= age < VISION_TIMEOUT_S:
            raise RuntimeError("Stale or repeated RealSense RGB-D sample")
        self.last_ns = stamp_ns
        self.sample_time = monotonic() - age
        rgb = self.bridge.imgmsg_to_cv2(msg.rgb, "bgr8").copy()
        if msg.depth.encoding != "16UC1" or rgb.shape[:2] != (msg.depth.height, msg.depth.width):
            raise RuntimeError("Expected aligned depth in millimetres")
        k = msg.rgb_camera_info.k
        intrinsics = tuple(map(float, (k[0], k[4], k[2], k[5])))
        if not all(map(math.isfinite, intrinsics)) or min(intrinsics[:2]) <= 0:
            raise RuntimeError("Invalid RealSense camera calibration")
        if self.intrinsics and self.intrinsics != intrinsics:
            raise RuntimeError("Camera calibration changed; rebuilding obstacle guard")
        self.intrinsics, self.focal_px = intrinsics, intrinsics[1]
        depth = self.bridge.imgmsg_to_cv2(msg.depth, "passthrough")
        return rgb, depth.astype(np.float32) * 0.001

    def release(self):
        pass  # The RealSense ROS driver owns the USB pipeline.


class HumanFollower(Node):
    def __init__(self, args):
        super().__init__("human_follow")
        self.armed = args.arm
        self.last_feedback = float("-inf")
        self.bridge = CvBridge()
        self.view = CommandView(self)
        self.inbox = FrameInbox(self.get_clock().now)
        self.cmd = self.create_publisher(Float64MultiArray, "/body_velocity_controller/commands", 1)
        self.overlay = self.create_publisher(Image, "~/overlay", 1)
        self.jpeg = self.create_publisher(CompressedImage, "~/overlay/compressed", 1)
        if args.realsense:
            self.create_subscription(RGBD, "/camera/camera/rgbd", self.inbox.put, qos_profile_sensor_data)
        if args.drive and not args.preview_follow:
            from control_msgs.msg import DynamicJointState
            self.create_subscription(DynamicJointState, "/dynamic_joint_states",
                                     self.feedback, qos_profile_sensor_data)
        if args.track:
            for action in ("lock", "release"):
                self.create_service(Trigger, "~/" + action, self.service(action))
        if args.start_gate:
            for action in ("start", "stop"):
                self.create_service(Trigger, "~/" + action, self.service(action))
        self.web = self.declare_parameter("web_preview", True).value
        self.web_host = self.declare_parameter("web_host", "127.0.0.1").value

    def web_waiting(self, message):
        if self.web:
            image = np.zeros((180, 640, 3), dtype=np.uint8)
            cv2.putText(image, message, (24, 97), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                        (225, 225, 225), 1, cv2.LINE_AA)
            ok, jpeg = cv2.imencode(".jpg", image)
            if ok:
                original.buffer.publish(jpeg.tobytes())

    def warm_camera(self, camera, use_realsense):
        if use_realsense:
            self.web_waiting("Waiting for RealSense color and depth")
        # The camera owns SDK recovery. A subscriber timeout must not reset a streaming D456.
        original.warm_up(camera, use_realsense, deadline_s=20.0)

    def service(self, action):
        def handle(request, response):
            if action == "start":
                original.run_state.started.set()
            elif action == "stop":
                original.run_state.stop_requested = True
                original.stop_event.set()
            else:
                original.commands.put(action)
            response.success = True
            response.message = action + " requested"
            return response
        return handle

    def feedback(self, msg):
        for name, values in zip(msg.joint_names, msg.interface_values):
            if name == "mcu":
                state = dict(zip(values.interface_names, values.values))
                v = state.get("sent_linear_velocity", float("nan"))
                fault = state.get("fault_hold", float("nan"))
                if math.isfinite(v) and math.isfinite(fault):
                    original.drive_command.set_sent(v, "wheel fault" if fault else "")
                    self.last_feedback = monotonic()
                break

    def command(self, v, omega, stamp, hard):
        now = monotonic()
        remaining = VISION_TIMEOUT_S - (now - stamp)
        feedback_lost = self.armed and now - self.last_feedback > VISION_TIMEOUT_S
        if hard or remaining <= 0 or feedback_lost or original.stop_event.is_set():
            hard, v, omega = True, 0.0, 0.0
        self.cmd.publish(Float64MultiArray(data=[float(v), float(omega), stamp, float(hard)]))
        self.view.publish(v, omega, remaining)

    def preview(self, image, jpeg, header):
        if self.overlay.get_subscription_count():
            msg = self.bridge.cv2_to_imgmsg(image, "bgr8")
            if header is not None:
                msg.header = header
            self.overlay.publish(msg)
        if self.jpeg.get_subscription_count():
            msg = CompressedImage(format="jpeg", data=jpeg.tobytes())
            if header is not None:
                msg.header = header
            self.jpeg.publish(msg)


def main():
    args = original.parse_args(remove_ros_args(sys.argv)[1:])
    original.person_target.CONFIDENCE_THRESHOLD = args.conf
    original.Handler.controls, original.Handler.gated = args.track, args.start_gate
    with ExitStack() as cleanup:
        rclpy.init()
        cleanup.callback(rclpy.try_shutdown)
        node = HumanFollower(args)
        cleanup.callback(node.destroy_node)
        node.context.on_shutdown(original.stop_event.set)
        executor = rclpy.executors.SingleThreadedExecutor(context=node.context)
        executor.add_node(node)

        def spin():
            try:
                executor.spin()
            except ExternalShutdownException:
                pass
            finally:
                original.stop_event.set()

        thread = threading.Thread(target=spin, name="ros_callbacks")
        thread.start()
        cleanup.callback(thread.join)
        cleanup.callback(executor.shutdown)
        if node.web:
            server = ThreadingHTTPServer((node.web_host, args.http_port), original.Handler)
            cleanup.callback(server.server_close)
            server.daemon_threads = True
            web = threading.Thread(target=server.serve_forever, daemon=True)
            web.start()
            cleanup.callback(web.join)
            cleanup.callback(server.shutdown)
            host = node.web_host
            if host == "0.0.0.0":
                host = socket.gethostname().split(".")[0] + ".local"
            node.get_logger().info(f"Human-follow web interface: http://{host}:{args.http_port}/")
            node.web_waiting("Starting human follower")
        try:
            model = Path(__file__).resolve().parent / "models" / original.person_target.MODEL_PATH.name
            finished = original.capture_loop(
                args, camera_factory=lambda: RosCamera(node.inbox, node.bridge),
                hailo_factory=HailoDetector, on_request=node.command, on_preview=node.preview,
                cpu_factory=lambda: original.PersonDetector(model), camera_warm_up=node.warm_camera)
            if not finished and rclpy.ok():
                raise SystemExit("Human follower stopped; see capture error above")
        except KeyboardInterrupt:
            pass
        finally:
            original.stop_event.set()
            if rclpy.ok():
                node.command(0.0, 0.0, monotonic(), True)


if __name__ == "__main__":
    main()
