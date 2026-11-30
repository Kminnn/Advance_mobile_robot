# ROS 2 following on Raspberry Pi 5

Run these commands in a Pi terminal with internet access. The installer sets up Pixi and an ARM64 RoboStack Humble environment inside this workspace. It builds the human follower and MCU hardware plugin, checks the ROS launch files and runs the face detector on a blank frame.

```bash
cd ~/robot_following_ros2
./install.sh
export PATH="$HOME/.pixi/bin:$PATH"
pixi run camera
```

The camera task starts the RealSense color and aligned depth streams. Press Ctrl+C to release the camera before starting the follower. The follow task starts its own driver, subscribes to synchronized RGB and aligned depth, and publishes a preview on demand.

```bash
pixi run follow
```

Preview mode leaves the serial port closed. The image shows the requested speed and turn rate. To use the MCU after checking the preview, stop the launch and choose one of the following commands. The serial port is detected automatically, or you can append `port:=/dev/ttyACM0` with the actual device path.

```bash
pixi run follow arm:=true turn_only:=true
# Full following, including forward movement
pixi run follow arm:=true
```

The ROS node uses this workspace’s `follower_core` package and 2023 YuNet model for OpenCV 4. It uses the original following gains and limits, the 20 Hz MCU heartbeat, the 0.4-second vision timeout and shutdown stops. The ROS version provides the annotated image and aligned depth as separate image topics.

## Launch the human follower with ros2_control

Stop any previous camera or follower launch with Ctrl+C. The human-follow task builds the two local ROS packages, checks that pluginlib can load and activate the MCU plugin with its serial port closed, and starts the RealSense driver, robot state publisher, controller manager and `/human_follow`. Its tracking, target lock, obstacle guard and pilot code are in `follower_core/`. The MCU backend and Hailo worker also load their Python helpers from that package.

```bash
cd ~/robot_following_ros2
pixi run human-follow
```

The default preview computes motion with the MCU port closed. The original browser page shows annotated video and the Lock and Release buttons. It displays a waiting image during camera startup. Open `http://127.0.0.1:8080/` on the Pi. To reach it from the PC, run `ssh -N -L 8080:127.0.0.1:8080 palmmy@raspberrypi.local` there and open the same address.

For direct access on your LAN, launch with `pixi run human-follow web_host:=0.0.0.0` and open `http://raspberrypi.local:8080/` on the PC. This makes the controls available to other hosts on that network while the launch runs. Add `'args:=--preview-follow --start-gate'` for the original Start and Stop buttons. For ROS-only operation use `web:=false`.

**Live following with motors enabled and web controls on the PC.** Stop any running preview with Ctrl+C, then run this on the Pi.

```bash
cd ~/robot_following_ros2
pixi run human-follow web_host:=0.0.0.0 'args:=--follow --arm'
```

On the PC, open `http://raspberrypi.local:8080/` and use **Lock** to select a person and begin following.

In another Pi terminal, from this workspace, check the controllers and operate the target lock.

```bash
pixi run ros2 control list_controllers
pixi run ros2 control list_hardware_interfaces
pixi run ros2 service call /human_follow/lock std_srvs/srv/Trigger '{}'
pixi run ros2 service call /human_follow/release std_srvs/srv/Trigger '{}'
```

Expect both `body_velocity_controller` and `mcu_state_broadcaster` to be active. For a serial test, stop preview and run `pixi run human-follow 'args:=--follow'`. This configures the MCU and sends only zero velocities. For live following, restart with `pixi run human-follow 'args:=--follow --arm'` and lock a person. The original tuning, logging and recording flags go in the same quoted argument. With `--start-gate`, the `/human_follow/start` and `/human_follow/stop` Trigger services also become available. Stop ends that run.

The human-follow launch starts the custom `native_camera` ROS node. It links the system RealSense SDK in `/usr/local` (2.59.1 on this Pi), which the original system Python program uses. Its pipeline requests BGR8 color and Z16 depth at 640×480 and 30 FPS and aligns depth to color with the SDK. The follower receives the full-resolution pair on `/camera/camera/rgbd`. Raw depth, color, aligned depth and their camera info are also available individually. The firmware's factory extrinsics supply the optical TF. For RViz, a separate worker publishes colored points from the native depth frame on `/camera/camera/depth/color/points` at up to 5 Hz, sampling every other pixel in each direction.

For the custom camera alone, stop any running camera program and use `pixi run native-camera`. The existing `pixi run camera` task starts the RoboStack driver. Run a single camera owner at a time. The system SDK headers and CMake package in `/usr/local` are needed to build the custom node.

The follower publishes its annotated preview on `/human_follow/overlay` and `/human_follow/overlay/compressed`. For Hailo, the node manages a helper using the Pi's system Python for the vendor SDK. CPU detection and video replay are also available through the original options.

The `follower_mcu_hardware/SerialSystem` plugin owns the 115200-baud USB connection. The MCU accepts body linear and angular velocity and performs wheel mixing and speed control in firmware. At 20 Hz the plugin applies the original speed ramp and fault recovery and writes the existing `V <m/s> <rad/s>` heartbeat. It sends zeros for an expired frame (400 ms), a hard stop or an unarmed run, and sends three zeros on shutdown. Inspect `/dynamic_joint_states` for the last body velocities written and the wheel-fault hold flag. These are command-side values. The RViz arrow shows the request before the MCU ramp.

## View from another machine

Open a ROS 2 Humble desktop terminal on the same multicast-capable LAN. For a native Humble desktop installation on Ubuntu, source `/opt/ros/humble/setup.bash` first. The Pi's Pixi tasks already set the same three variables.

```bash
export ROS_DOMAIN_ID=42
export ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 node list
rviz2
```

Look for `/camera/camera` and either `/human_follow` or `/face_follow`. In RViz use **Add → Image**, select a topic, and set **Reliability Policy → Best Effort**.

| Image topic | View |
| --- | --- |
| `/camera/camera/color/image_raw` | Full-resolution camera color |
| `/camera/camera/aligned_depth_to_color/image_raw` | Depth in millimetres, registered to color |
| `/face_follow/overlay` | Face boxes and steering during face following |
| `/human_follow/overlay` | Person boxes, target lock, steering and depth during human following |

The camera and both follower launches enable the colored point cloud. In RViz use **Add → By topic → /camera/camera/depth/color/points → PointCloud2** and set its reliability to **Best Effort**. Use **Global Options → Fixed Frame → base_footprint** with either follower or the robot model. For the standalone camera without a model publisher, use `camera_link`. Its axes follow the tilted camera mount.

If the remote node list is empty, run `pixi run ros2 node list` in a second Pi terminal in this directory. If the nodes are visible there, check the viewer's domain and multicast/UDP connectivity. Guest Wi-Fi client isolation can block discovery even with matching domain IDs.

If the human follower loses RGB-D, it holds motion at zero and waits for five fresh frames during recovery. The camera node owns the USB pipeline. It reopens the pipeline on an SDK error or after three seconds without a new color/depth pair, with up to three reopens in 30 seconds. A subscriber timeout cannot power-cycle the D456. A persistent outage ends the launch.

If several nodes print `sequence size exceeds remaining buffer`, check `echo "$ROS_DISTRO"` in the terminal that starts RViz. Use Humble on both machines. To isolate the Pi from other DDS participants on the LAN, stop the running launch and run `pixi run env ROS_LOCALHOST_ONLY=1 ros2 launch human_follower_ros human_follow.launch.py` on the Pi. Stop that test and use `pixi run human-follow` to reconnect the PC.

## Robot model, TF and requested motion

The human and face follower launches include the model. For a camera-only session, run `pixi run robot-model` in a second Pi terminal. This standalone task also works with all hardware disconnected. Run just one model publisher per robot.

From a ROS 2 Humble desktop shell on the PC, copy and open the prepared view:

```bash
scp palmmy@raspberrypi.local:~/robot_following_ros2/robot.rviz ~/robot.rviz
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
rviz2 -d ~/robot.rviz
```

The fixed frame is `base_footprint`, on the ground under the axle midpoint. Positive X is forward, Y is left and Z is up. The URDF publishes fixed wheel mounts and the camera mount. The camera driver supplies its own downstream optical frames when active. The model has no encoder odometry.

With the camera streaming, check the frame stamped on a cloud and its transform from the ground in a second Pi terminal.

```bash
pixi run ros2 topic echo /camera/camera/depth/color/points --field header --once --qos-reliability best_effort
pixi run ros2 run tf2_ros tf2_echo base_footprint camera_depth_optical_frame
```

The native cloud uses `camera_depth_optical_frame`. Its initial mount assumes 5 degrees upward and places the depth lens over the axle midpoint in X and Y. The horizontal lens offset is an estimate.

To measure the RViz pitch, keep the robot stationary on a level floor with unobstructed floor visible in the lower half of the depth image. Leave `pixi run human-follow` in preview or `pixi run camera` streaming. In another Pi terminal run:

```bash
cd ~/robot_following_ros2
pixi run calibrate-pitch
```

After it prints the angle, restart the human follower or standalone robot model. With RViz fixed to `base_footprint`, the floor points should run parallel to the grid. The measurement uses the native rectified depth and its camera calibration and saves only pitch to `rviz_pitch_deg.txt`. To use a measured angle for one launch, pass `rviz_pitch_deg:=<degrees>` (positive down, negative up). Both options affect the camera mount TF for visualization. The follower still passes the original color image, aligned depth, camera intrinsics and its original `--camera-pitch` and `--camera-height` parameters to the tracker and pilot.

The human launch defaults to `--preview-follow`. Lock a target in the existing web preview to see requests with the serial port closed. Green shows one second of requested linear travel. The amber arc shows the requested turn direction, including turns in place. A zero or stale request clears the arrows. The markers on `/robot/command_markers` and the values on `/robot/requested_velocity` reflect the vision controller before the MCU's final arming, ramp and fault checks.

| Geometry | Basis |
| --- | --- |
| Wheel spacing 0.210 m and diameter 0.075 m | Dimensions from the original MCU firmware. The wheel centers in `robot.urdf` are at Y = ±0.105 m and Z = 0.0375 m above the floor. |
| Camera center 0.180 m above floor, initial pitch 5 degrees up | Mount defaults in `follower_core/depth_camera.py`. The RViz calibration takes precedence for the displayed pitch. |
| Chassis footprint 0.185 × 0.185 m | Centered on the axle and flush with both inner tire faces, using 0.210 m wheel spacing and 0.025 m tire thickness. |
| Chassis height 0.12376 m at the default camera pose | The lower face sits at axle height (0.0375 m above the floor). The flat upper face meets the bottom edge of the tilted camera at 0.16126 m above the floor. |
| Estimated dimensions | Tire thickness 0.025 m. Camera box 0.03 × 0.12 × 0.035 m, centered over the axle in X and Y pending a mount-offset measurement. |
# Advance_mobile_robot
                       