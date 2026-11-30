#pragma once

#include <dlfcn.h>
#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include <array>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace follower_mcu {
namespace py = pybind11;

// Keep all Python references and GIL ownership in the transport. The system
// interface can be activated, written and deactivated from different threads.
class McuTransport {
 public:
  void open(const std::unordered_map<std::string, std::string> &config) {
    std::lock_guard<std::mutex> lock(mutex_);
    static std::once_flag init;
    std::call_once(init, [] {
      // pluginlib loads libraries locally. Binary Python modules need global symbols.
      if (!dlopen(FOLLOWER_LIBPYTHON, RTLD_NOW | RTLD_GLOBAL)) {
        throw std::runtime_error(dlerror());
      }
      if (!Py_IsInitialized()) {
        Py_InitializeEx(0);
        PyEval_SaveThread();
      }
    });
    py::gil_scoped_acquire gil;
    auto path = py::module_::import("sys").attr("path");
    const auto &workspace = config.at("workspace");
    if (!path.attr("__contains__")(workspace).cast<bool>()) {
      path.attr("insert")(0, workspace);
    }
    backend_ = py::module_::import("mcu_backend").attr("McuBackend")(config);
  }

  void reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (backend_) {
      py::gil_scoped_acquire gil;
      backend_.attr("reset")();
    }
  }

  std::array<double, 3> write(const std::array<double, 4> &command) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!backend_) return {};
    py::gil_scoped_acquire gil;
    return backend_.attr("tick")(command[0], command[1], command[2], command[3])
        .cast<std::array<double, 3>>();
  }

  void close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (backend_) {
      py::gil_scoped_acquire gil;
      auto backend = std::move(backend_);
      backend.attr("close")();
    }
  }

 private:
  std::mutex mutex_;
  py::object backend_;
};
}  // namespace follower_mcu
