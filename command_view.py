"""Display the controller request in base_link. These topics are observation only."""
import argparse
from http.client import HTTPException
import json
import math
from time import monotonic
from urllib.error import URLError
from urllib.request import urlopen

import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, TwistStamped
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


class CommandView:
    def __init__(self, node):
        self.node = node
        self.twist = node.create_publisher(TwistStamped, "/robot/requested_velocity", 1)
        self.markers = node.create_publisher(MarkerArray, "/robot/command_markers", 1)

    def publish(self, v, w, remaining):
        if remaining <= 0:
            v = w = 0.0
        command = TwistStamped()
        command.header.frame_id = "base_link"
        command.header.stamp = self.node.get_clock().now().to_msg()
        command.twist.linear.x, command.twist.angular.z = float(v), float(w)
        self.twist.publish(command)
        markers = []
        for index, kind in enumerate((Marker.ARROW, Marker.LINE_STRIP, Marker.ARROW)):
            marker = Marker(header=command.header, ns="requested_motion", id=index, type=kind)
            marker.pose.orientation.w = 1.0
            marker.lifetime = Duration(nanosec=max(1, int(min(0.4, remaining) * 1e9)))
            marker.action = Marker.DELETE
            marker.color.a = 1.0
            markers.append(marker)
        straight, arc, tip = markers
        if v:
            straight.action = Marker.ADD
            straight.color.g = 1.0
            straight.scale.x, straight.scale.y = 0.015, 0.035
            # One second of commanded translation, drawn above the body.
            straight.points = [Point(z=0.18), Point(x=float(v), z=0.18)]
        if w:
            # A signed yaw arc about the axle; arrowhead tangent to the arc.
            arc.action = tip.action = Marker.ADD
            arc.color.r = tip.color.r = 1.0
            arc.color.g = tip.color.g = 0.55
            arc.scale.x = 0.009
            tip.scale.x, tip.scale.y = 0.009, 0.025
            angle = math.copysign(min(math.pi, max(0.25, abs(w))), w)
            for i in range(17):
                a = angle * i / 16
                arc.points.append(Point(x=0.18 * math.cos(a), y=0.18 * math.sin(a), z=0.17))
            tip.points = [arc.points[-5], arc.points[-1]]
        self.markers.publish(MarkerArray(markers=markers))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, type=int)
    port = parser.parse_args().port
    rclpy.init()
    node = Node("human_command_view")
    view = CommandView(node)

    def poll():
        try:
            with urlopen(f"http://127.0.0.1:{port}/command.json", timeout=0.15) as response:
                data = json.load(response)
            # Both processes use the Pi's monotonic clock.
            remaining = data["expires"] - monotonic()
            view.publish(data["v"], data["omega"], remaining)
        except (OSError, URLError, HTTPException, ValueError, KeyError):
            view.publish(0.0, 0.0, 0.0)

    node.create_timer(0.1, poll)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
