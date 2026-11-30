#include "mcu_transport.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <vector>

#include "hardware_interface/system_interface.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"

namespace follower_mcu {
using Callback = hardware_interface::CallbackReturn;
using Result = hardware_interface::return_type;
using State = rclcpp_lifecycle::State;

class SerialSystem final : public hardware_interface::SystemInterface {
 public:
  ~SerialSystem() override { close(); }

  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override {
    std::vector<hardware_interface::CommandInterface> interfaces;
    for (size_t i = 0; i < command_.size(); ++i) {
      interfaces.emplace_back("mcu", command_names_[i], &command_[i]);
    }
    return interfaces;
  }

  std::vector<hardware_interface::StateInterface> export_state_interfaces() override {
    std::vector<hardware_interface::StateInterface> interfaces;
    for (size_t i = 0; i < sent_.size(); ++i) {
      interfaces.emplace_back("mcu", state_names_[i], &sent_[i]);
    }
    return interfaces;
  }

  Callback on_activate(const State &) override {
    command_.fill(std::numeric_limits<double>::quiet_NaN());
    sent_.fill(0.0);
    try {
      transport_.open(info_.hardware_parameters);
      return Callback::SUCCESS;
    } catch (const std::exception &e) {
      RCLCPP_ERROR(logger_, "MCU activation failed: %s", e.what());
      close();
      return Callback::ERROR;
    }
  }

  Callback on_deactivate(const State &) override { return close(); }
  Callback on_cleanup(const State &) override { return close(); }
  Callback on_shutdown(const State &) override { return close(); }
  Callback on_error(const State &) override { return close(); }

  Result perform_command_mode_switch(const std::vector<std::string> &start,
                                     const std::vector<std::string> &stop) override {
    auto uses_mcu = [](const auto &keys) {
      return std::any_of(keys.begin(), keys.end(), [](const auto &key) {
        return key.rfind("mcu/", 0) == 0;
      });
    };
    if (uses_mcu(start) || uses_mcu(stop)) {
      command_.fill(std::numeric_limits<double>::quiet_NaN());
      try {
        transport_.reset();
      } catch (const std::exception &e) {
        RCLCPP_ERROR(logger_, "MCU stop failed: %s", e.what());
        close();
        return Result::ERROR;
      }
    }
    return Result::OK;
  }

  // The MCU stream reports faults. The transport records the last velocity written.
  // Read-side values are latched after each serial tick.
  Result read(const rclcpp::Time &, const rclcpp::Duration &) override { return Result::OK; }

  Result write(const rclcpp::Time &, const rclcpp::Duration &) override {
    try {
      sent_ = transport_.write(command_);
      return Result::OK;
    } catch (const std::exception &e) {
      RCLCPP_ERROR(logger_, "MCU heartbeat failed: %s", e.what());
      close();
      return Result::ERROR;
    }
  }

 private:
  Callback close() {
    sent_.fill(0.0);
    try {
      transport_.close();
      return Callback::SUCCESS;
    } catch (const std::exception &e) {
      RCLCPP_ERROR(logger_, "MCU close failed: %s", e.what());
      return Callback::ERROR;
    }
  }

  rclcpp::Logger logger_{rclcpp::get_logger("follower_mcu")};
  McuTransport transport_;
  const std::array<const char *, 4> command_names_{"linear_velocity", "angular_velocity", "sample_time", "hard_stop"};
  const std::array<const char *, 3> state_names_{"sent_linear_velocity", "sent_angular_velocity", "fault_hold"};
  std::array<double, 4> command_{};
  std::array<double, 3> sent_{};
};
}  // namespace follower_mcu
PLUGINLIB_EXPORT_CLASS(follower_mcu::SerialSystem, hardware_interface::SystemInterface)
