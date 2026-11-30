"""Newline-delimited JSON measurements over USB serial or console preview, and the MCU settings
that mcu_shell.py and human_drive.py share."""

import json
from time import monotonic

# Encoder counts per WHEEL turn (x4 quadrature), measured on the left wheel on 2026-11-11
# (10 turns, +-0.5%). Not the datasheet value: the gear ratio and encoder pulses of the
# motors are unknown. The firmware has its own copy.
COUNTS_PER_TURN = 11165

# What forward following needs from the MCU (human_drive.open_link and mcu_shell --hold-forward
# push these; both check the reply).
HARD_MAX_V = 0.7                 # m/s: never sent faster, whatever --max-v says
# MINDRIVE: the compiled 115 was set on USB power; on the 3S LiPo its first tick would kick a
# forward start to about 2 m/s. 35 is the turn floor, enough to start a wheel.
FORWARD_MINDRIVE = 35
# RPM: 0.7 m/s with a 1.5 rad/s correction is about 198 RPM; the firmware allows up to 200 and its
# default 45 is 0.18 m/s.
FORWARD_MAX_RPM = 200
# The floor, not the lifted wheels, sets the speed loop for following (operator bench runs of
# mcu_shell.py --hold-turn 1.0 on the floor, 2026-11-16, docs/results.md). A turn in place needs
# duty 41 to 62 (left) and 50 to 68 (right) to start, about three times what lifted wheels need,
# so a start is pushed at FORWARD_MINTURN and kicked at 73; LOW 42 keeps the duty from falling
# into the stall zone; ROLL 0.12 stops the first counts of a push (backlash, a flexing tyre) from
# being taken for a wheel that is turning, which had ended the push early; and KP 0.002 (lifted
# wheels: 0.0008) damped the swing that remained: the measured speed stayed between 1,800 and
# 11,300 counts/s for a 4,976 target, against 130 to 16,900. With the wheels lifted this gain may
# oscillate.
FORWARD_LOOP_SETTINGS = {"LOW": 42, "KICK": 73, "KP": 0.002, "KI": 0.003}
FORWARD_MINTURN = 65
FORWARD_ROLL = 0.12

# --set (mcu_shell.py) and --cfg (human_follow.py) try a speed-loop value for one run, without a
# reflash or an edit. Only these keys, and only finite numbers; the firmware range-checks again.
SET_KEYS = ("LOW", "KICK", "KP", "KI", "TOP", "MINTURN", "MINDRIVE", "MAX", "SLEW", "ROLL")


def parse_set(text):
    """'LOW=32' -> 'CFG LOW 32'. Raises ValueError for an unknown key or a value that is not a
    finite number."""
    key, _, value = text.partition("=")
    key = key.strip().upper()
    if key not in SET_KEYS:
        raise ValueError(f"the key must be one of {', '.join(SET_KEYS)}")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError("the value must be a finite number")
    return f"CFG {key} {number:g}"


class MCUOutput:
    def __init__(self, port=None, baud_rate=115200, rate_hz=10):
        if rate_hz <= 0 or baud_rate <= 0:
            raise ValueError("Send rate and baud rate must be positive.")
        self.serial = None
        self.failed = False
        self.interval = 1 / rate_hz
        self.last_sent = float("-inf")
        self.last_state = None
        self.last_seq = -1
        if port:
            import serial

            self.serial = serial.Serial(port, baudrate=baud_rate, timeout=0, write_timeout=0.1)

    def send(self, data, force=False):
        now = monotonic()
        state = (data["active"], data["face_detected"], data["depth_valid"], data["fresh"])
        # Loss/validity changes bypass the normal rate limit.
        if not force and state == self.last_state and now - self.last_sent < self.interval:
            return
        line = json.dumps(data, separators=(",", ":"), allow_nan=False)
        if self.serial is not None:
            packet = (line + "\n").encode("utf-8")
            try:
                if self.serial.write(packet) != len(packet):
                    raise OSError("Incomplete MCU serial write.")
            except OSError:
                self.failed = True
                raise
        print(line, flush=True)
        self.last_sent = now
        self.last_state = state
        self.last_seq = data["seq"]

    def close(self):
        if self.serial is not None:
            self.serial.close()
