import json
from pathlib import Path
import shlex
import sys

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, Shutdown,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start(context):
    project = Path(__file__).resolve().parent
    sys.path.insert(0, str(project))
    from follower_core.human_follow import parse_args
    from robot_description import model_xml, rviz_model

    args = shlex.split(LaunchConfiguration("args").perform(context))
    if "-h" in args or "--help" in args:
        return [ExecuteProcess(cmd=[sys.executable, str(project / "human_follow_node.py"), "--help"],
                               output="screen")]
    options = parse_args(args)
    config = {
        "workspace": str(project), "port": options.port or "auto",
        "serial": str(options.drive and not options.preview_follow).lower(),
        "arm": str(options.arm).lower(), "forward": str(options.forward).lower(),
        "cfg": json.dumps(options.cfg), "min_v": str(options.min_v),
        "max_v": str(options.max_v if options.forward else 0.0), "max_omega": str(options.max_omega),
    }
    xml = model_xml(options.camera_height, options.camera_pitch, hardware=config)
    description = {"robot_description": ParameterValue(xml, value_type=str)}
    display_xml = rviz_model(xml, LaunchConfiguration("rviz_pitch_deg").perform(context))
    actions = [
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": ParameterValue(display_xml, value_type=str)}],
             output="screen"),
        Node(package="controller_manager", executable="ros2_control_node",
             parameters=[description, str(project / "controllers.yaml")], output="screen",
             on_exit=Shutdown(reason="Controller manager exited")),
    ]
    if options.realsense:
        actions.append(Node(package="human_follower_ros", executable="native_camera",
                            output="screen", on_exit=Shutdown(reason="Camera node exited")))
    web = LaunchConfiguration("web").perform(context)
    follower = Node(
        package="human_follower_ros", executable="human_follow_node.py", arguments=args,
        parameters=[{"web_preview": web == "true",
                     "web_host": ParameterValue(LaunchConfiguration("web_host"), value_type=str)}],
        output="screen",
        on_exit=Shutdown(reason="Human follower exited"))
    spawner = Node(package="controller_manager", executable="spawner",
                   arguments=["mcu_state_broadcaster", "body_velocity_controller",
                              "--controller-manager-timeout", "60"], output="screen")

    def after_spawn(event, launch_context):
        if event.returncode:
            return [Shutdown(reason="MCU controllers could not be activated")]
        return [follower]

    actions.extend([RegisterEventHandler(OnProcessExit(target_action=spawner, on_exit=after_spawn)),
                    spawner])
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("args", default_value="--preview-follow",
                              description="Original human follower options; preview opens no MCU port."),
        DeclareLaunchArgument("web", default_value="true", choices=["true", "false"],
                              description="Serve the original human-follow browser controls and video."),
        DeclareLaunchArgument("web_host", default_value="127.0.0.1",
                              description="Address for the web interface. Use 0.0.0.0 for LAN access."),
        DeclareLaunchArgument("rviz_pitch_deg", default_value="",
                              description="Visualization-only camera pitch in degrees, positive down. "
                                          "Defaults to the saved floor calibration or the modeled mount."),
        OpaqueFunction(function=start),
    ])
