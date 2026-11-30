import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def start_follower(context):
    command = [sys.executable, str(Path(__file__).with_name("face_follow_node.py"))]
    if LaunchConfiguration("arm").perform(context) == "true":
        command.append("--arm")
    else:
        command.append("--no-serial")
    if LaunchConfiguration("turn_only").perform(context) == "true":
        command.append("--turn-only")
    port = LaunchConfiguration("port").perform(context)
    if port:
        command.extend(["--port", port])
    return [ExecuteProcess(cmd=command, output="screen")]


def generate_launch_description():
    driver = Path(get_package_share_directory("realsense2_camera")) / "launch" / "rs_launch.py"
    settings = {
        "config_file": str(Path(__file__).with_name("realsense.yaml").resolve()),
        "enable_color": "true", "enable_depth": "true", "enable_sync": "true",
        "align_depth.enable": "true", "enable_rgbd": "true", "pointcloud.enable": "true",
        "rgb_camera.color_profile": "640x480x30", "depth_module.depth_profile": "640x480x30",
    }
    return LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            str(Path(__file__).with_name("robot_model.launch.py")))),
        DeclareLaunchArgument("arm", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("turn_only", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("port", default_value=""),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(driver)),
                                 launch_arguments=settings.items()),
        OpaqueFunction(function=start_follower),
    ])
