"""Measure the displayed depth camera pitch from a stationary view of a level floor."""
from collections import deque
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import monotonic

from cv_bridge import CvBridge
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from robot_description import RVIZ_PITCH_FILE
from follower_core.depth_camera import fit_floor


class PitchMeasurement(Node):
    def __init__(self):
        super().__init__("measure_rviz_pitch")
        self.bridge = CvBridge()
        self.fits = deque(maxlen=12)
        self.pitch = None
        self.pairs = 0
        self.last_stamp = -1
        self.next_fit = 0.0
        depth = message_filters.Subscriber(self, Image, "/camera/camera/depth/image_rect_raw",
                                           qos_profile=qos_profile_sensor_data)
        info = message_filters.Subscriber(self, CameraInfo, "/camera/camera/depth/camera_info",
                                          qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.TimeSynchronizer([depth, info], 8)
        self.sync.registerCallback(self.measure)

    def measure(self, image, info):
        self.pairs += 1
        now = monotonic()
        stamp = image.header.stamp.sec * 10**9 + image.header.stamp.nanosec
        if now < self.next_fit or stamp <= self.last_stamp:
            return
        self.next_fit, self.last_stamp = now + 0.15, stamp
        if (image.encoding != "16UC1" or image.header.frame_id != info.header.frame_id
                or (image.width, image.height) != (info.width, info.height)):
            return
        # P is the rectified depth camera projection. Some drivers supply only K.
        intrinsics = (info.p[0], info.p[5], info.p[2], info.p[6])
        if min(intrinsics[:2]) <= 0:
            intrinsics = (info.k[0], info.k[4], info.k[2], info.k[5])
        if not np.all(np.isfinite(intrinsics)) or min(intrinsics[:2]) <= 0:
            return
        depth = self.bridge.imgmsg_to_cv2(image, "passthrough")
        fit = fit_floor(depth.astype(np.float32) * 0.001, intrinsics)
        if fit is None or fit.height_m <= 0 or fit.rms_m > 0.02:
            self.fits.clear()
            return
        self.fits.append(fit)
        if len(self.fits) == self.fits.maxlen:
            angles = [sample.pitch_deg for sample in self.fits]
            if max(angles) - min(angles) <= 2.0:
                self.pitch = median(angles)


def main():
    rclpy.init()
    node = PitchMeasurement()
    try:
        print("Measuring RViz pitch. Keep the robot still on a level floor with open floor "
              "visible in the lower half of the depth image.", flush=True)
        deadline = monotonic() + 40
        while rclpy.ok() and node.pitch is None and monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.25)
        if node.pitch is None:
            if not node.pairs:
                raise SystemExit("No synchronized depth and CameraInfo received. Start 'pixi run "
                                 "camera' or use an already streaming human-follow launch.")
            raise SystemExit("Could not fit a stable floor across 12 frames. Keep the wheels "
                             "stationary and clear the floor in front of the depth camera.")
        with NamedTemporaryFile(mode="w", dir=RVIZ_PITCH_FILE.parent, delete=False) as pending:
            pending.write(f"{node.pitch:.3f}\n")
        Path(pending.name).replace(RVIZ_PITCH_FILE)
        height = median(fit.height_m for fit in node.fits)
        print(f"Saved RViz pitch {node.pitch:+.2f} degrees (positive down). "
              f"Fitted lens height {height:.2f} m. Restart human-follow or robot-model to apply.")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
