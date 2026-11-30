"""Build the shared robot description for RViz and ros2_control."""
import math
from pathlib import Path
from xml.etree import ElementTree as ET


RVIZ_PITCH_FILE = Path(__file__).resolve().with_name("rviz_pitch_deg.txt")


def rviz_model(xml, pitch="", *, calibration=RVIZ_PITCH_FILE):
    """Adjust only the displayed camera joint, in degrees positive down."""
    if pitch == "":
        try:
            pitch = calibration.read_text().strip()
        except FileNotFoundError:
            return xml
    degrees = float(pitch)
    if not math.isfinite(degrees) or abs(degrees) > 90:
        raise ValueError("rviz_pitch_deg must be finite and between -90 and 90 degrees")
    robot = ET.fromstring(xml)
    mount = robot.find("./joint[@name='camera_mount']/origin")
    roll, _, yaw = mount.get("rpy").split()
    mount.set("rpy", f"{roll} {math.radians(degrees)} {yaw}")
    return ET.tostring(robot, encoding="unicode")


def model_xml(height="", pitch="", hardware=None):
    robot = ET.parse(Path(__file__).with_name("robot.urdf"))
    mount = robot.find("./joint[@name='camera_mount']/origin")
    if height != "":
        axle = robot.find("./joint[@name='axle_height']/origin")
        mount.set("xyz", f"0 0 {float(height) - float(axle.get('xyz').split()[2])}")
    if pitch != "":
        mount.set("rpy", f"0 {math.radians(float(pitch))} 0")
    if height != "" or pitch != "":
        # The chassis starts at the axle; its flat top touches the tilted camera box.
        camera = robot.find("./link[@name='camera_link']/visual/geometry/box")
        length, _, thickness = map(float, camera.get("size").split())
        tilt = float(mount.get("rpy").split()[1])
        half_extent_z = (length * abs(math.sin(tilt)) + thickness * abs(math.cos(tilt))) / 2
        chassis_height = float(mount.get("xyz").split()[2]) - half_extent_z
        if chassis_height <= 0:
            raise ValueError("The camera bottom must be above the axle to fit the chassis.")
        visual = robot.find("./link[@name='base_link']/visual")
        box = visual.find("geometry/box")
        chassis_length, chassis_width, _ = box.get("size").split()
        box.set("size", f"{chassis_length} {chassis_width} {chassis_height}")
        visual.find("origin").set("xyz", f"0 0 {chassis_height / 2}")
    if hardware is not None:
        control = ET.SubElement(robot.getroot(), "ros2_control", name="FollowerMCU", type="system")
        device = ET.SubElement(control, "hardware")
        ET.SubElement(device, "plugin").text = "follower_mcu_hardware/SerialSystem"
        for name, value in hardware.items():
            ET.SubElement(device, "param", name=name).text = value
        mcu = ET.SubElement(control, "gpio", name="mcu")
        for name in ("linear_velocity", "angular_velocity", "sample_time", "hard_stop"):
            ET.SubElement(mcu, "command_interface", name=name)
        for name in ("sent_linear_velocity", "sent_angular_velocity", "fault_hold"):
            ET.SubElement(mcu, "state_interface", name=name)
    return ET.tostring(robot.getroot(), encoding="unicode")
