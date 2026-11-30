"""Transport used inside the ros2_control SystemInterface at its 20 Hz write tick."""
import json
import math
from time import monotonic

from follower_core.human_drive import (DriveCommand, FaultRecovery, HARD_MAX_OMEGA, HARD_MAX_V,
                                       SpeedRamp, VISION_TIMEOUT_S, drive_tick, open_link, stop_robot)


class McuBackend:
    def __init__(self, config):
        self.link = None
        self.command = DriveCommand()
        self.faults = FaultRecovery()
        self.ramp = SpeedRamp(min_v=float(config["min_v"]))
        self.max_v = float(config["max_v"])
        self.max_omega = float(config["max_omega"])
        self.armed = config["arm"] == "true"
        self.enabled_since = monotonic()
        if config["serial"] == "true":
            self.link = open_link(None if config["port"] == "auto" else config["port"], forward=config["forward"] == "true",
                                  extra_settings=json.loads(config["cfg"]))
        elif self.armed:
            raise ValueError("Arming requires the MCU serial interface")
        self.reset()

    def reset(self):
        self.enabled_since = monotonic()
        self.ramp.step(self.enabled_since, 0.0, hard=True)
        if self.link is not None:
            stop_robot(self.link)

    def tick(self, v, omega, stamp, hard_stop):
        now = monotonic()
        fresh = self.enabled_since <= stamp <= now and now - stamp <= VISION_TIMEOUT_S
        valid = (math.isfinite(v) and 0 <= v <= min(self.max_v, HARD_MAX_V) and
                 math.isfinite(omega) and abs(omega) <= min(self.max_omega, HARD_MAX_OMEGA))
        hard = hard_stop != 0.0 or not (valid and fresh)
        self.command.publish(0.0 if hard else omega, "", now, v=0.0 if hard else v, hard=hard)
        if self.link is None:
            return (0.0, 0.0, 0.0)
        sent, turn, _ = drive_tick(self.link, self.command, self.armed, now, self.ramp,
                                   self.max_omega, self.max_v, self.faults)
        return sent, turn, float(self.faults.holding(now))

    def close(self):
        if self.link is not None:
            try:
                stop_robot(self.link)
            finally:
                self.link.close()
                self.link = None
