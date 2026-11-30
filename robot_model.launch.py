import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start_model(context):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from robot_description import model_xml, rviz_model
    pitch = LaunchConfiguration("camera_pitch").perform(context)
    description = model_xml(LaunchConfiguration("camera_height").perform(context), pitch)
    display_pitch = LaunchConfiguration("rviz_pitch_deg").perform(context)
    description = rviz_model(description, display_pitch or pitch)
    return [Node(package="robot_state_publisher", executable="robot_state_publisher",
                 parameters=[{"robot_description": description}],
                 output="screen")]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("camera_height", default_value=""),
        DeclareLaunchArgument("camera_pitch", default_value=""),
        DeclareLaunchArgument("rviz_pitch_deg", default_value=""),
        OpaqueFunction(function=start_model),
    ])
