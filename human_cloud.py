"""Publish the human follower's aligned, colored depth samples for RViz."""
import argparse
from array import array
from http.client import HTTPException
from urllib.request import urlopen

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField


def cloud_message(stamp_ns, payload):
    point_step = 16
    if len(payload) % point_step:
        raise ValueError("Incomplete XYZ/RGB point")
    cloud = PointCloud2()
    cloud.header.frame_id = "camera_link"
    cloud.header.stamp.sec, cloud.header.stamp.nanosec = divmod(stamp_ns, 10**9)
    cloud.fields = [
        PointField(name=name, offset=index * 4, datatype=PointField.FLOAT32, count=1)
        for index, name in enumerate(("x", "y", "z", "rgb"))
    ]
    cloud.height = 1
    cloud.width = len(payload) // point_step
    cloud.point_step = point_step
    cloud.row_step = len(payload)
    cloud.is_bigendian = False
    cloud.is_dense = True
    cloud.data = array("B", payload)
    return cloud


class HumanCloud(Node):
    def __init__(self, port):
        super().__init__("human_follow_pointcloud")
        self.url = f"http://127.0.0.1:{port}/pointcloud.bin"
        self.cloud = self.create_publisher(
            PointCloud2, "/camera/camera/depth/color/points", qos_profile_sensor_data)
        self.last_stamp = None
        self.create_timer(0.2, self.poll)

    def poll(self):
        if not self.cloud.get_subscription_count():
            return
        try:
            with urlopen(self.url, timeout=0.3) as response:
                if response.status == 204:
                    return
                stamp = int(response.headers["X-Frame-Time-Ns"])
                if stamp == self.last_stamp:
                    return
                message = cloud_message(stamp, response.read())
        except (OSError, HTTPException, ValueError, TypeError):
            return
        self.cloud.publish(message)
        self.last_stamp = stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    rclpy.init()
    node = HumanCloud(args.port)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
