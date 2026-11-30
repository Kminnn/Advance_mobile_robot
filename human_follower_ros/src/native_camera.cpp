// D456 capture for the human follower, using the Pi's native librealsense SDK.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <rs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <realsense2_camera_msgs/msg/extrinsics.hpp>
#include <realsense2_camera_msgs/msg/rgbd.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2/LinearMath/Transform.hpp>
#include <tf2_ros/static_transform_broadcaster.h>

namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;
using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;
using realsense2_camera_msgs::msg::Extrinsics;
using realsense2_camera_msgs::msg::RGBD;
using std_msgs::msg::Header;
using geometry_msgs::msg::TransformStamped;
constexpr char depth_frame[] = "camera_depth_optical_frame";
constexpr char color_frame[] = "camera_color_optical_frame";

template<typename Message>
using Publisher = typename rclcpp::Publisher<Message>::SharedPtr;

CameraInfo camera_info(const rs2::stream_profile & stream, const std::string & frame) {
    const auto i = stream.as<rs2::video_stream_profile>().get_intrinsics();
    CameraInfo info;
    info.header.frame_id = frame;
    info.width = i.width;
    info.height = i.height;
    info.distortion_model = i.model == RS2_DISTORTION_KANNALA_BRANDT4 ? "equidistant" : "plumb_bob";
    info.d.assign(i.coeffs, i.coeffs + (info.distortion_model == "equidistant" ? 4 : 5));
    info.k = {i.fx, 0, i.ppx, 0, i.fy, i.ppy, 0, 0, 1};
    info.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    info.p = {i.fx, 0, i.ppx, 0, 0, i.fy, i.ppy, 0, 0, 0, 1, 0};
    return info;
}

TransformStamped transform(const Header & parent, const std::string & child, const tf2::Transform & pose) {
    TransformStamped msg;
    msg.header = parent;
    msg.child_frame_id = child;
    const auto & p = pose.getOrigin();
    auto & t = msg.transform.translation;
    t.x = p.x(); t.y = p.y(); t.z = p.z();
    const auto q = pose.getRotation().normalized();
    auto & r = msg.transform.rotation;
    r.x = q.x(); r.y = q.y(); r.z = q.z(); r.w = q.w();
    return msg;
}

Image image(const rs2::video_frame & frame, const Header & header, bool depth) {
    Image msg;
    msg.header = header;
    msg.width = frame.get_width();
    msg.height = frame.get_height();
    msg.encoding = depth ? "16UC1" : "bgr8";
    msg.step = msg.width * (depth ? 2 : 3);
    msg.data.resize(msg.step * msg.height);
    const auto * data = static_cast<const uint8_t *>(frame.get_data());
    const auto stride = frame.get_stride_in_bytes();
    const double scale_mm = depth ? frame.as<rs2::depth_frame>().get_units() * 1000.0 : 1.0;
    for (unsigned row = 0; row < msg.height; ++row) {
        const auto * src = data + row * stride;
        auto * dst = msg.data.data() + row * msg.step;
        if (std::abs(scale_mm - 1.0) < 1e-6) {
            std::memcpy(dst, src, msg.step);
        } else {
            for (unsigned x = 0; x < msg.width; ++x) {
                uint16_t value;
                std::memcpy(&value, src + 2 * x, sizeof(value));
                value = static_cast<uint16_t>(std::min(65535L, std::lround(value * scale_mm)));
                std::memcpy(dst + 2 * x, &value, sizeof(value));
            }
        }
    }
    return msg;
}

PointCloud2 colored_cloud(rs2::pointcloud & mapper, const rs2::depth_frame & depth,
                          const rs2::video_frame & color, const Header & header) {
    mapper.map_to(color);
    const auto points = mapper.calculate(depth);
    const auto * vertices = points.get_vertices();
    const auto * uv = points.get_texture_coordinates();
    const auto * pixels = static_cast<const uint8_t *>(color.get_data());
    PointCloud2 cloud;
    cloud.header = header;
    cloud.height = 1;
    cloud.is_dense = true;
    cloud.point_step = 16;
    for (const auto * name : {"x", "y", "z", "rgb"}) {
        PointField field;
        field.name = name;
        field.offset = 4 * cloud.fields.size();
        field.datatype = PointField::FLOAT32;
        field.count = 1;
        cloud.fields.push_back(field);
    }
    const int width = depth.get_width(), height = depth.get_height();
    const int color_width = color.get_width(), color_height = color.get_height();
    const int color_stride = color.get_stride_in_bytes();
    cloud.data.resize(((width + 1) / 2) * ((height + 1) / 2) * cloud.point_step);
    for (int y = 0; y < height; y += 2) {
        for (int x = 0; x < width; x += 2) {
            const int i = y * width + x;
            const auto & p = vertices[i];
            if (!(p.z > 0) || !std::isfinite(p.z)) continue;
            const auto & t = uv[i];
            if (!(t.u >= 0 && t.u < 1 && t.v >= 0 && t.v < 1)) continue;
            const int cx = std::min(color_width - 1, static_cast<int>(t.u * color_width + 0.5f));
            const int cy = std::min(color_height - 1, static_cast<int>(t.v * color_height + 0.5f));
            const auto * bgr = pixels + cy * color_stride + 3 * cx;
            const uint32_t rgb = (uint32_t(bgr[2]) << 16) | (uint32_t(bgr[1]) << 8) | bgr[0];
            auto * dst = cloud.data.data() + cloud.point_step * cloud.width++;
            static_assert(sizeof(rs2::vertex) == 3 * sizeof(float));
            std::memcpy(dst, &p, 12);
            std::memcpy(dst + 12, &rgb, 4);
        }
    }
    cloud.row_step = cloud.width * cloud.point_step;
    cloud.data.resize(cloud.row_step);
    return cloud;
}

// Keep the acquisition age across alignment, ROS transport and inference. The SDK
// supplies host arrival time in milliseconds even for cameras using a hardware clock.
int64_t arrival_ns(const rs2::frame & frame, int64_t before_wait) {
    if (frame.supports_frame_metadata(RS2_FRAME_METADATA_TIME_OF_ARRIVAL)) {
        const auto ms = frame.get_frame_metadata(RS2_FRAME_METADATA_TIME_OF_ARRIVAL);
        if (ms > 0) return ms * 1000000LL;
    }
    return before_wait;
}

class NativeCamera : public rclcpp::Node {
public:
    NativeCamera() : Node("camera", "/camera"), tf_(*this) {
        auto qos = rclcpp::SensorDataQoS().keep_last(1);
        rgbd_ = create_publisher<RGBD>("~/rgbd", qos);
        color_ = create_publisher<Image>("~/color/image_raw", qos);
        aligned_ = create_publisher<Image>("~/aligned_depth_to_color/image_raw", qos);
        raw_ = create_publisher<Image>("~/depth/image_rect_raw", qos);
        color_info_ = create_publisher<CameraInfo>("~/color/camera_info", qos);
        aligned_info_ = create_publisher<CameraInfo>("~/aligned_depth_to_color/camera_info", qos);
        raw_info_ = create_publisher<CameraInfo>("~/depth/camera_info", qos);
        cloud_ = create_publisher<PointCloud2>("~/depth/color/points", qos);
        extrinsics_ = create_publisher<Extrinsics>("~/extrinsics/depth_to_color",
                                                    rclcpp::QoS(1).transient_local());
    }

    void configure(const rs2::pipeline_profile & profile) {
        const auto depth = profile.get_stream(RS2_STREAM_DEPTH);
        const auto color = profile.get_stream(RS2_STREAM_COLOR);
        depth_cal_ = camera_info(depth, depth_frame);
        color_cal_ = camera_info(color, color_frame);
        const auto extr = depth.get_extrinsics_to(color);
        Extrinsics msg;
        std::copy_n(extr.rotation, 9, msg.rotation.begin());
        std::copy_n(extr.translation, 3, msg.translation.begin());
        extrinsics_->publish(msg);

        // TF specifies the child pose in its parent. The SDK matrix is column-major.
        const auto pose = color.get_extrinsics_to(depth);
        const auto * r = pose.rotation;
        const auto * t = pose.translation;
        const tf2::Transform depth_from_color(tf2::Matrix3x3(r[0],r[3],r[6], r[1],r[4],r[7], r[2],r[5],r[8]),
                                              tf2::Vector3(t[0],t[1],t[2]));
        const tf2::Transform optical(tf2::Quaternion(-0.5,0.5,-0.5,0.5));
        Header h;
        h.stamp = now();
        h.frame_id = "camera_link";
        std::vector<TransformStamped> tree;
        tree.push_back(transform(h, "camera_depth_frame", tf2::Transform::getIdentity()));
        tree.push_back(transform(h, "camera_color_frame", optical * depth_from_color * optical.inverse()));
        h.frame_id = "camera_depth_frame";
        tree.push_back(transform(h, depth_frame, optical));
        h.frame_id = "camera_color_frame";
        tree.push_back(transform(h, color_frame, optical));
        tf_.sendTransform(tree);
    }

    void publish_pair(const rs2::depth_frame & depth, const rs2::video_frame & color,
                      const rs2::depth_frame & aligned, const rclcpp::Time & stamp) {
        color_cal_.header.stamp = depth_cal_.header.stamp = stamp;
        const bool pair = rgbd_->get_subscription_count() > 0;
        RGBD rgbd;
        if (pair || color_->get_subscription_count()) {
            rgbd.rgb = image(color, color_cal_.header, false);
            if (color_->get_subscription_count()) color_->publish(rgbd.rgb);
        }
        if (pair || aligned_->get_subscription_count()) {
            rgbd.depth = image(aligned, color_cal_.header, true);
            if (aligned_->get_subscription_count()) aligned_->publish(rgbd.depth);
        }
        if (pair) {
            rgbd.header = color_cal_.header;
            rgbd.rgb_camera_info = rgbd.depth_camera_info = color_cal_;
            rgbd_->publish(rgbd);
        }
        if (raw_->get_subscription_count()) raw_->publish(image(depth, depth_cal_.header, true));
        if (raw_info_->get_subscription_count()) raw_info_->publish(depth_cal_);
        if (aligned_info_->get_subscription_count()) aligned_info_->publish(color_cal_);
        if (color_info_->get_subscription_count()) color_info_->publish(color_cal_);
    }

    void stream(rs2::pipeline & pipeline) {
        configure(pipeline.get_active_profile());
        rs2::align align(RS2_STREAM_COLOR);
        rs2::pointcloud mapper;
        std::future<void> cloud_job;  // joined before mapper and pipeline go out of scope
        auto next_cloud = Clock::now();
        auto last_pair = Clock::now();
        uint64_t last_color = 0, last_depth = 0;
        bool first = true;
        while (rclcpp::ok()) {
            if (Clock::now() - last_pair > 3s)
                throw std::runtime_error("No new synchronized color and depth frames for 3 seconds");
            const auto before_wait = now().nanoseconds();
            rs2::frameset frames;
            if (!pipeline.try_wait_for_frames(&frames, 500)) continue;
            const auto color = frames.get_color_frame();
            const auto depth = frames.get_depth_frame();
            if (!color || !depth) continue;
            if (!first && (last_color == color.get_frame_number() || last_depth == depth.get_frame_number()))
                continue;
            const auto aligned = align.process(frames).as<rs2::frameset>().get_depth_frame();
            if (!aligned) continue;
            if (first)
                RCLCPP_INFO(get_logger(), "Receiving synchronized %dx%d color and aligned depth.",
                            color.get_width(), color.get_height());
            first = false;
            last_color = color.get_frame_number();
            last_depth = depth.get_frame_number();
            last_pair = Clock::now();
            const auto stamp = rclcpp::Time(std::min(arrival_ns(color, before_wait), arrival_ns(depth, before_wait)));
            publish_pair(depth, color, aligned, stamp);

            // A slow RViz subscriber can only occupy one cloud job. Capture never waits for it.
            if (!cloud_->get_subscription_count() || last_pair < next_cloud) continue;
            if (cloud_job.valid() && cloud_job.wait_for(0s) != std::future_status::ready) continue;
            next_cloud = last_pair + 200ms;
            cloud_job = std::async(std::launch::async, [this, &mapper, depth, color, h=depth_cal_.header] {
                try {
                    cloud_->publish(colored_cloud(mapper, depth, color, h));
                } catch (const std::exception & e) {
                    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Point cloud: %s", e.what());
                }
            });
        }
    }
private:
    tf2_ros::StaticTransformBroadcaster tf_;
    CameraInfo depth_cal_, color_cal_;
    Publisher<RGBD> rgbd_;
    Publisher<Image> color_, aligned_, raw_;
    Publisher<CameraInfo> color_info_, aligned_info_, raw_info_;
    Publisher<PointCloud2> cloud_;
    Publisher<Extrinsics> extrinsics_;
};
}  // namespace

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);
    auto camera = std::make_shared<NativeCamera>();
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(camera);
    auto callbacks = std::thread([&executor] { executor.spin(); });
    RCLCPP_INFO(camera->get_logger(), "Native librealsense %s. BGR8 and Z16, 640x480 at 30 FPS.", NATIVE_RS_VERSION);
    std::deque<Clock::time_point> failures;
    int status = 0;
    while (rclcpp::ok()) {
        try {
            rs2::pipeline pipeline;
            rs2::config cfg;
            cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 30);
            cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);
            pipeline.start(cfg);
            camera->stream(pipeline);
        } catch (const std::exception & e) {
            if (!rclcpp::ok()) break;
            const auto now = Clock::now();
            while (!failures.empty() && now - failures.front() > 30s) failures.pop_front();
            failures.push_back(now);
            if (failures.size() > 3) {
                RCLCPP_ERROR(camera->get_logger(), "Camera recovery exhausted: %s", e.what());
                status = 1;
                break;
            }
            RCLCPP_WARN(camera->get_logger(), "Reopening the SDK pipeline in one second: %s", e.what());
            std::this_thread::sleep_for(1s);
        }
    }
    rclcpp::shutdown();
    callbacks.join();
    return status;
}
