#include <iostream>

#include "hardware_interface/system_interface.hpp"
#include "pluginlib/class_loader.hpp"

int main(int argc, char **argv) {
  if (argc != 2) return 1;
  // Exercise the installed plugin registry and embedded interpreter without hardware.
  pluginlib::ClassLoader<hardware_interface::SystemInterface> loader(
      "hardware_interface", "hardware_interface::SystemInterface");
  auto system = loader.createUniqueInstance("follower_mcu_hardware/SerialSystem");
  hardware_interface::HardwareInfo info;
  info.name = "FollowerMCU";
  info.hardware_parameters = {{"workspace", argv[1]}, {"arm", "false"}, {"serial", "false"},
                              {"min_v", "0.2"}, {"max_v", "0.7"}, {"max_omega", "1.1"}};
  const auto success = hardware_interface::CallbackReturn::SUCCESS;
  if (system->on_init(info) != success) return 1;
  auto commands = system->export_command_interfaces();
  auto states = system->export_state_interfaces();
  if (commands.size() != 4 || states.size() != 3) return 1;
  const rclcpp_lifecycle::State previous;
  if (system->on_activate(previous) != success) return 1;
  if (system->write(rclcpp::Time(0, 0), rclcpp::Duration::from_seconds(0.05)) !=
      hardware_interface::return_type::OK) return 1;
  for (const auto &state : states) {
    if (state.get_value() != 0.0) return 1;
  }
  if (system->on_deactivate(previous) != success) return 1;
  std::cout << "MCU plugin loaded, activated in preview, wrote zeros and deactivated.\n";
  return 0;
}
