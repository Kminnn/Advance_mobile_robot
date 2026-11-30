"""Drive commands for the human follower: "V <v> <omega>" at 20 Hz.

The vision thread turns each frame into a DriveCommand (drive_request); the send thread
(drive_loop) ramps the speed and writes it, zeros included, because the command stream is the
MCU's heartbeat. Without --forward the top speed is zero, so the robot only turns in place.

drive_request keeps the locked person DISTANCE_M ahead from the filtered depth distance, never
reverses, and says "stop at once" (hard) for anything but a verified lock or a fresh frame. Four
things stop the robot, independently: that, a vision result older than VISION_TIMEOUT_S, a wheel
fault (FaultRecovery clears it, a few tries), and the MCU's own 400 ms receive watchdog. Unless
armed, only zeros are ever sent.

Every number is a reasoned starting value or a bench measurement noted beside it; the bench runs
are in docs/results.md.
"""

import math
import sys
import threading
from time import monotonic, sleep

from collections import namedtuple

from .mcu_link import (COUNTS_PER_TURN, FORWARD_LOOP_SETTINGS, FORWARD_MAX_RPM, FORWARD_MINDRIVE,
                      FORWARD_MINTURN, FORWARD_ROLL, HARD_MAX_V)

SEND_HZ = 20.0
# A vision result older than this is not acted on. The camera loop runs much faster; this
# catches a stalled or dead capture.
VISION_TIMEOUT_S = 0.4

# ---- Turning. Bench, 3S LiPo: the speed loop holds a turn within about 10% at 1.5 rad/s, mostly
# at 1.0, and is rough at 0.5, so a turn from standstill is either 0 or at least MIN_OMEGA.
# MAX_OMEGA and MIN_OMEGA are the values the operator found best on the floor (2026-11-16): faster
# overshot (the camera picture is about 0.15 s old when the turn is decided).
TURN_KP = 2.0                    # rad/s per unit of offset (-1 to 1), from the dead-zone edge
DEAD_ZONE = 0.2                  # standstill: turning starts when the person is this far off-centre
MAX_OMEGA = 1.1
MIN_OMEGA = 1.0
HARD_MAX_OMEGA = 1.6             # never sent faster, whatever the arguments say
# Once turning in place, keep going until the person is within this, or has crossed the centre
# line: every start is a breakaway lurch on the floor, so a person hovering around the start edge
# must not make it start and stop again and again.
TURN_STOP_DEAD_ZONE = 0.08
MOVING_V = 0.10                  # above this the wheels already turn fast: no minimum turn rate
MOVING_DEAD_ZONE = 0.05          # offset dead zone while moving
# A person beyond EDGE_LEAD_FROM who is still moving outward gets extra turn, EDGE_LEAD_GAIN
# rad/s per (offset/s), at most EDGE_LEAD_MAX, so they are less likely to leave the picture.
EDGE_LEAD_FROM = 0.4
EDGE_LEAD_GAIN = 0.5
EDGE_LEAD_MAX = 0.5

# ---- Following distance and speed.
# Most people preferred about 2 m in a follow-me study, and the earlier team found 1.5-2.0 m the
# practical range (1.0 m left too little braking room).
FOLLOW_DISTANCE_M = 2.0
FOLLOW_DEAD_ZONE_M = 0.15        # +-: inside it the robot just matches the person's speed
FOLLOW_KP = 0.5                  # m/s per metre of gap error; gentle, feed-forward does the work
# 0.7 m/s keeps up with a slow walk (the earlier 0.5 could not). The stopping distance in
# depth_camera grows with its square, to about 0.8 m, close to the camera's 0.5 m blind zone.
MAX_FORWARD_V = 0.7              # --max-v; the hard limit, HARD_MAX_V, is in mcu_link
TOO_CLOSE_M = 1.0                # nearer than this: no forward speed (and never reverse)
SLOW_BELOW_M = 1.5               # between TOO_CLOSE_M and this the speed is scaled down linearly
# Farther than this: wait, keep turning. Such a distance may also mean the lock is on the wrong
# thing, and the D456's depth is noisy beyond about 6 m and absent past 8 m. --too-far.
TOO_FAR_M = 7.0
# Full forward speed while the person is this far off-centre, falling to none at the second
# (about 16 and 34 degrees): the turn rate steers, so a sharp S-walk is an arc. No hard gate.
HEADING_FULL_OFFSET = 0.3
HEADING_ZERO_OFFSET = 0.7
# The speed loop stalls and lurches below about 5,000 counts/s on the floor (0.106 m/s; bench
# 2026-11-12), and in an arc the inner wheel runs at v - omega * 0.105. So a forward request under
# MIN_FORWARD_V is zero, and a start from rest begins at it. --min-v.
MIN_FORWARD_V = 0.20
FORWARD_ACCEL = 0.4              # m/s^2 speeding up: the firmware applies a new target at once
FORWARD_DECEL = 1.0              # m/s^2 slowing down; the braking depth_camera allows for
DEPTH_HOLD_S = 0.3               # a missing distance is held this long, then the speed ramps down
FILTER_ALPHA = 0.4               # alpha-beta filter on the distance: position gain ...
FILTER_BETA = 0.08               # ... and rate gain (about alpha^2 / (2 - alpha): well damped)
MAX_CLOSING_MPS = 1.5            # the gap cannot change faster than a person walks plus the robot

# ---- MCU. Pushed on every start, because the firmware keeps its settings in RAM.
# Speed loop for the 3S LiPo with the wheels lifted (mcu_shell.py --duty-sweep: both wheels gain
# about 600 counts/s per duty step above duty 8.5, 97,000 counts/s at duty 170).
SPEED_LOOP_SETTINGS = {"LOW": 12, "KICK": 45, "TOP": 97000, "KP": 0.0008, "KI": 0.0055}
# CFG MINTURN is the duty that starts a stopped wheel (the speed loop does the rest); CFG MAX is
# the duty at full commanded speed.
MIN_TURN_PWM = 35
MAX_PWM = 170
# A wheel that does not turn for 1 s makes the MCU stop everything and latch a fault ("ERR V
# fault"), ignoring every non-zero command until it gets V 0 0. The follower asks for a turn while
# the person is off-centre, so without this it never turned again: it sends zeros for
# FAULT_CLEAR_S (which clears the latch) and tries again, at most FAULT_RETRIES times in
# FAULT_WINDOW_S; a wheel that really is jammed then rests FAULT_COOLDOWN_S.
FAULT_CLEAR_S = 0.3
FAULT_RETRIES = 3
FAULT_WINDOW_S = 10.0
FAULT_COOLDOWN_S = 5.0


class DriveCommand:
    """The latest request, handed from the vision thread to the send thread. hard asks the send
    loop to drop the speed at once instead of ramping it down."""

    def __init__(self):
        self._lock = threading.Lock()
        self.v = 0.0
        self.omega = 0.0
        self.hard = False
        self.reason = "starting"
        self.stamp = float("-inf")
        self.sent_v = 0.0                  # what the send loop last sent, read by the vision side
        self.status = ""                   # a note from the send loop, e.g. a wheel fault

    def publish(self, omega, reason, now, v=0.0, hard=False):
        with self._lock:
            self.omega, self.reason, self.stamp, self.v, self.hard = omega, reason, now, v, hard

    def read(self):
        """(v, omega, reason, stamp, hard)"""
        with self._lock:
            return self.v, self.omega, self.reason, self.stamp, self.hard

    def set_sent(self, v, status=""):
        with self._lock:
            self.sent_v, self.status = v, status

    def read_sent(self):
        """(speed last sent, status note)"""
        with self._lock:
            return self.sent_v, self.status


def turn_request(follow, fresh, turn_kp=TURN_KP, dead_zone=DEAD_ZONE, max_omega=MAX_OMEGA,
                 min_omega=0.0):
    """(omega, reason) for a follow_target() result. Zero unless the lock is verified.

    Positive omega turns left (REP-103), so a target to the right gives a negative one. A turn
    slower than min_omega (but not zero) is raised to min_omega: the motors cannot hold a slow
    turn smoothly, so a correction is either off or at least that fast."""
    if not follow.valid:
        return 0.0, f"stop: {follow.state}"
    from .outer_loop_check import follow_request
    _, omega, reason = follow_request(
        follow.horizontal_error, None, None, False, fresh,
        turn_kp=turn_kp, dead_zone=dead_zone, max_omega=max_omega)
    if omega != 0.0 and abs(omega) < min_omega:
        omega = math.copysign(min_omega, omega)
    return omega, reason


class DistanceFilter:
    """Alpha-beta filter on the person's distance: a smoothed distance and its rate of change.

    One depth reading is noisy (a few cm up close, more far away) and the rate is what the
    forward law needs, so both come from here. A missing reading is bridged for DEPTH_HOLD_S by
    holding the last estimate (not extrapolating it); after that there is no estimate until a new
    reading arrives, which starts the filter afresh."""

    def __init__(self, alpha=FILTER_ALPHA, beta=FILTER_BETA, hold_s=DEPTH_HOLD_S):
        self.alpha, self.beta, self.hold_s = alpha, beta, hold_s
        self.distance = None
        self.rate = 0.0
        self.time = float("-inf")           # the time of the last reading

    def update(self, now, measured):
        """(distance, rate), or (None, 0.0) once the readings have been missing too long."""
        if measured is None or not math.isfinite(measured):
            if self.distance is not None and now - self.time <= self.hold_s:
                return self.distance, self.rate
            self.distance, self.rate = None, 0.0
            return None, 0.0
        dt = now - self.time
        if self.distance is None or dt > self.hold_s:
            self.distance, self.rate = measured, 0.0
        else:
            dt = max(dt, 1e-3)
            predicted = self.distance + self.rate * dt
            residual = measured - predicted
            self.distance = predicted + self.alpha * residual
            self.rate += self.beta * residual / dt
            self.rate = max(-MAX_CLOSING_MPS, min(self.rate, MAX_CLOSING_MPS))
        self.time = now
        return self.distance, self.rate


def drive_request(follow, distance, rate, v_robot, fresh, max_v=MAX_FORWARD_V,
                  target_m=FOLLOW_DISTANCE_M, turn_kp=TURN_KP, max_omega=MAX_OMEGA,
                  min_omega=MIN_OMEGA, clear_scale=1.0, min_v=MIN_FORWARD_V,
                  dead_zone=DEAD_ZONE, too_far=TOO_FAR_M):
    """(v, omega, reason, hard) for a follow_target() result and the filtered distance.

    v_robot is the speed the robot is doing now (what was last sent). The person's walking speed
    is that plus the rate at which the gap opens, and v follows it with a gentle correction of
    the gap: v = v_person + KP * (distance - target), measured from the dead-zone edge. v is
    never negative, is zero closer than TOO_CLOSE_M and beyond too_far, is scaled down between
    TOO_CLOSE_M and SLOW_BELOW_M and by how far off-centre the person is, and a result under
    min_v is zero. clear_scale (0 to 1) is the obstacle check's slow-down. max_v 0 (no --forward)
    means turn only: v is zero and the distance is not used.

    hard means "stop at once, do not ramp": no verified lock, or a stale frame. A missing
    distance is not hard: the speed ramps down and the turn continues (unlike the face follower,
    which stops everything). The turn is the standstill law (dead_zone, minimum rate) when the
    robot is not moving, and a plain proportional one while it is."""
    if not follow.valid:
        return 0.0, 0.0, f"stop: {follow.state}", True
    if not fresh:
        return 0.0, 0.0, "stale frame", True

    max_v = min(abs(max_v), HARD_MAX_V)
    v, reason = 0.0, "following"
    if max_v == 0.0:
        reason = "turn only"
    elif distance is None:
        reason = "depth lost, slowing"
    else:
        person = max(0.0, min(v_robot + rate, max_v))
        error = distance - target_m
        if abs(error) <= FOLLOW_DEAD_ZONE_M:
            error = 0.0
        else:
            error -= math.copysign(FOLLOW_DEAD_ZONE_M, error)
        v = max(0.0, min(person + FOLLOW_KP * error, max_v))
        if distance < TOO_CLOSE_M:
            v, reason = 0.0, "too close"
        elif distance < SLOW_BELOW_M:
            v *= (distance - TOO_CLOSE_M) / (SLOW_BELOW_M - TOO_CLOSE_M)
        if distance > too_far:
            v, reason = 0.0, "too far, waiting"
        offset = abs(follow.horizontal_error)
        taper = (HEADING_ZERO_OFFSET - offset) / (HEADING_ZERO_OFFSET - HEADING_FULL_OFFSET)
        taper = max(0.0, min(taper, 1.0))
        if v > 0.0 and taper < 1.0:
            v *= taper
            if v == 0.0:
                reason = "turning first"
        v *= max(0.0, min(clear_scale, 1.0))
        if v < min_v:
            if reason == "following":
                reason = "close enough"
            v = 0.0

    if max(v, v_robot) < MOVING_V:
        omega, _ = turn_request(follow, fresh, turn_kp, dead_zone, max_omega, min_omega)
    else:
        omega, _ = turn_request(follow, fresh, turn_kp, MOVING_DEAD_ZONE, max_omega)
    omega = edge_lead(follow, omega, max_omega)
    return v, omega, reason, False


class TurnHold:
    """Hysteresis for turning in place: the dead zone to give drive_request for this frame.

    Not turning, it is `start`. Once the robot is turning in place toward someone on one side it
    is `stop` (smaller) for as long as they stay on that side, so the turn runs on until they are
    nearly centred; when they cross the centre line, or the turn ends for any reason (a moving
    robot, a stop, a lost lock), it falls back to `start`. update() is called with the frame's
    result."""

    def __init__(self, start=DEAD_ZONE, stop=TURN_STOP_DEAD_ZONE):
        self.start, self.stop = start, min(stop, start)
        self.side = 0                         # which side the person was on when it began

    def dead_zone(self, offset):
        if self.side and offset is not None and offset * self.side > 0:
            return self.stop
        return self.start

    def update(self, offset, omega, v, v_robot, hard=False):
        standing = max(v, v_robot) < MOVING_V
        if hard or not standing or offset is None or omega == 0.0:
            self.side = 0
        else:
            self.side = 1 if offset > 0 else -1


def edge_lead(follow, omega, max_omega):
    """omega plus the extra turn for a person near the edge who is still moving outward. The
    robot's own turning shows up in the same image rate, so a person who is coming back toward
    the centre (or whom the robot is already turning onto) gets no extra."""
    offset, rate = follow.horizontal_error, follow.horizontal_rate
    if (offset is None or rate is None or not math.isfinite(rate)
            or abs(offset) < EDGE_LEAD_FROM or offset * rate <= 0):
        return omega
    lead = min(EDGE_LEAD_GAIN * abs(rate), EDGE_LEAD_MAX)
    omega -= math.copysign(lead, offset)                  # a target on the right is a right turn
    limit = min(abs(max_omega), HARD_MAX_OMEGA)
    return max(-limit, min(omega, limit))


class SpeedRamp:
    """The forward speed actually sent: it speeds up at FORWARD_ACCEL and slows at FORWARD_DECEL
    (the firmware applies a new target at once, so a step from 0 to 0.7 m/s would be a lurch).
    A start from rest begins at min_v and a slow-down below it ends at zero, so it never
    dwells in the speeds the loop cannot hold. step(hard=True) is zero immediately."""

    def __init__(self, accel=FORWARD_ACCEL, decel=FORWARD_DECEL, min_v=MIN_FORWARD_V):
        self.accel, self.decel, self.min_v = accel, decel, min_v
        self.v = 0.0
        self.time = None

    def step(self, now, target, hard=False):
        dt = 0.0 if self.time is None else max(0.0, min(now - self.time, 0.25))
        self.time = now
        if hard or not math.isfinite(target) or target < self.min_v:
            if hard or self.v <= self.min_v:
                self.v = 0.0
            else:
                self.v = max(0.0, self.v - self.decel * dt)
                if self.v < self.min_v:
                    self.v = 0.0
            return self.v
        if self.v < self.min_v:
            self.v = self.min_v
        elif target > self.v:
            self.v = min(target, self.v + self.accel * dt)
        else:
            self.v = max(target, self.v - self.decel * dt)
        return self.v


class FaultRecovery:
    """Reads the MCU's replies and, on a wheel fault, holds the robot at zero long enough to clear
    the MCU's latch, then lets the turn try again. feed() takes the bytes read this tick;
    holding() says whether to send zeros now; status is a short text for the overlay."""

    def __init__(self, clear_s=FAULT_CLEAR_S, retries=FAULT_RETRIES, window_s=FAULT_WINDOW_S,
                 cooldown_s=FAULT_COOLDOWN_S, report=None):
        self.clear_s, self.retries = clear_s, retries
        self.window_s, self.cooldown_s = window_s, cooldown_s
        self.report = report or (lambda text: print(text, file=sys.stderr, flush=True))
        self.hold_until = float("-inf")
        self.faults = []                          # when the recent faults happened
        self.status = ""
        self._pending = b""

    def feed(self, data, now):
        self._pending += data
        while b"\n" in self._pending:
            line, _, self._pending = self._pending.partition(b"\n")
            text = line.decode("ascii", errors="replace").strip()
            if text.startswith("ERR V fault (") and now >= self.hold_until:
                self._on_fault(text, now)
        if len(self._pending) > 400:              # no newline for a long time: not a reply
            self._pending = b""

    def _on_fault(self, text, now):
        self.faults = [t for t in self.faults if now - t < self.window_s] + [now]
        if len(self.faults) > self.retries:
            self.hold_until = now + self.cooldown_s
            self.faults = []
            self.status = f"WHEEL FAULT x{self.retries + 1}: resting {self.cooldown_s:.0f} s"
            self.report(f"\n{text}; {self.retries + 1} faults in {self.window_s:.0f} s, so the "
                        f"robot rests for {self.cooldown_s:.0f} s (is a wheel jammed?)")
        else:
            self.hold_until = now + self.clear_s
            self.status = f"wheel fault, clearing (try {len(self.faults)}/{self.retries})"
            self.report(f"\n{text}; clearing it with zeros and trying again "
                        f"({len(self.faults)}/{self.retries})")

    def holding(self, now):
        if now >= self.hold_until:
            self.status = ""
            return False
        return True


Decision = namedtuple("Decision", "v omega reason hard raw distance obstacle corridor note")


class Pilot:
    """One frame's driving decision, from the locked person and the depth image.

    max_v 0 (no --forward) turns in place only and needs no depth. Otherwise it filters the
    person's distance, asks drive_request what to do, and lets the obstacle check (guard, an
    ObstacleGuard, or None when the camera could not give its intrinsics, which refuses to move)
    stop or slow it. Keeps the distance filter and the turn hysteresis between frames."""

    def __init__(self, max_v=0.0, guard=None, distance=FOLLOW_DISTANCE_M, min_v=MIN_FORWARD_V,
                 too_far=TOO_FAR_M, turn_kp=TURN_KP, max_omega=MAX_OMEGA, min_omega=MIN_OMEGA,
                 dead_zone=DEAD_ZONE, stop_zone=TURN_STOP_DEAD_ZONE):
        self.guard = guard
        self.options = dict(max_v=max_v, target_m=distance, min_v=min_v, too_far=too_far,
                            turn_kp=turn_kp, max_omega=max_omega, min_omega=min_omega)
        self.filter = DistanceFilter()
        self.hold = TurnHold(dead_zone, stop_zone)

    def step(self, follow, box, depth_m, now, fresh, v_sent):
        """A Decision. raw: the torso distance this frame; distance: the filtered one; obstacle:
        the Obstacle result (or None); corridor: the watched path for the preview; note: a text
        line about the nearest obstacle point."""
        from .depth_camera import SLOW_BAND, corridor_outline, person_distance, stop_distance
        raw = None if box is None else person_distance(depth_m, box)
        offset = follow.horizontal_error
        if self.options["max_v"] == 0.0:                     # turn only: no depth, no obstacles
            v, omega, reason, hard = drive_request(
                follow, None, 0.0, v_sent, fresh, dead_zone=self.hold.dead_zone(offset),
                **self.options)
            self.hold.update(offset, omega, v, v_sent, hard)
            return Decision(v, omega, reason, hard, raw, None, None, None, "")
        distance, rate = self.filter.update(now, raw)
        ask = dict(distance=distance, rate=rate, v_robot=v_sent, fresh=fresh,
                   dead_zone=self.hold.dead_zone(offset), **self.options)
        v_ask = drive_request(follow, **ask)[0]
        seen = corridor = None
        note = ""
        if self.guard is not None:
            # Brake from the faster of what it does now and what it would do next.
            seen = self.guard.check(depth_m, now, max(v_sent, v_ask), box, distance)
            far = SLOW_BAND * stop_distance(max(v_sent, v_ask))
            corridor = corridor_outline(self.guard.intrinsics, self.guard.camera_height,
                                        self.guard.pitch_deg, far)
            if seen.where is not None:
                ahead, side, high = seen.where
                note = (f"Nearest point: {ahead:.2f} m ahead, {abs(side):.2f} m "
                        f"{'left' if side > 0 else 'right'}, {high:.2f} m high ({seen.count} pts)")
        if self.guard is None:                      # no intrinsics: nothing checks the path
            v, omega, reason, hard = 0.0, 0.0, "no camera intrinsics", True
        elif seen.stop:
            v, omega, reason, hard = 0.0, 0.0, seen.reason, True
        else:
            v, omega, reason, hard = drive_request(follow, clear_scale=seen.scale, **ask)
            if seen.scale < 1.0 and v > 0.0:
                reason = seen.reason
        self.hold.update(offset, omega, v, v_sent, hard)
        return Decision(v, omega, reason, hard, raw, distance, seen, corridor, note)


def drive_line(v, omega, armed, max_omega=MAX_OMEGA, max_v=MAX_FORWARD_V):
    """The bytes for one tick. v is limited to 0..max_v (never reverse, never above HARD_MAX_V);
    unarmed, or with a value that is not a number, zeros are sent."""
    if not armed or not math.isfinite(v) or not math.isfinite(omega):
        v = omega = 0.0
    top = min(abs(max_v), HARD_MAX_V)
    limit = min(abs(max_omega), HARD_MAX_OMEGA)
    v = max(0.0, min(v, top))
    omega = max(-limit, min(omega, limit))
    return f"V {v:.3f} {omega:.3f}\n".encode("ascii")


def drive_tick(link, command, armed, now, ramp, max_omega=MAX_OMEGA, max_v=MAX_FORWARD_V,
               recovery=None):
    """Write one command: the ramped speed and the turn, or zeros if vision has stalled, the
    request says stop at once, or a wheel fault is being cleared (recovery). Returns (v, omega,
    reason) as sent, for the caller to show. Raises OSError if the write fails."""
    v, omega, reason, stamp, hard = command.read()
    if now - stamp > VISION_TIMEOUT_S:
        v, omega, reason, hard = 0.0, 0.0, "vision stalled", True
    if recovery is not None:
        if link.in_waiting:
            recovery.feed(link.read(link.in_waiting), now)
        if recovery.holding(now):
            v, omega, reason, hard = 0.0, 0.0, "wheel fault, clearing", True
    sent = ramp.step(now, v if armed else 0.0, hard or not armed)
    if hard:
        omega = 0.0
    command.set_sent(sent, "" if recovery is None else recovery.status)
    link.write(drive_line(sent, omega, armed, max_omega, max_v))
    link.flush()
    if link.in_waiting:
        reply = link.read(link.in_waiting)
        if recovery is not None:
            recovery.feed(reply, now)
    return sent, (omega if armed else 0.0), reason


def drive_loop(link, command, armed, stop_event, max_omega=MAX_OMEGA, max_v=MAX_FORWARD_V,
               min_v=MIN_FORWARD_V, clock=monotonic, nap=sleep):
    """Fixed 20 Hz, zeros included: the command stream is the MCU's heartbeat. A write error
    stops the program."""
    period = 1.0 / SEND_HZ
    next_send = clock()
    ramp = SpeedRamp(min_v=min_v)
    recovery = FaultRecovery()
    while not stop_event.is_set():
        now = clock()
        if now < next_send:
            nap(min(period, next_send - now))
            continue
        next_send = max(now, next_send + period)
        try:
            drive_tick(link, command, armed, now, ramp, max_omega, max_v, recovery)
        except OSError as exc:
            print(f"\nserial write failed: {exc}", file=sys.stderr, flush=True)
            stop_event.set()
            return


def stop_robot(link):
    """Three stops, because the one that matters is the one that arrives."""
    for _ in range(3):
        try:
            link.write(b"V 0.000 0.000\n")
            link.flush()
        except OSError:
            break


def open_link(port=None, baud=115200, counts_per_turn=COUNTS_PER_TURN, extra_settings=(),
              forward=False):
    """Open the MCU's serial port and push the speed-loop settings, closed loop always: with the
    3S LiPo the open-loop duty map is about 26 times too fast for a slow turn.

    The firmware keeps its settings in RAM, so they are pushed on every start. The MCU must
    confirm the closed loop (CLOSED=1), which firmware from before it cannot: that raises
    instead of silently driving open loop.

    forward also pushes the MINDRIVE and wheel RPM limit that forward speeds need and the
    floor-tuned loop (FORWARD_*, from the bench runs in docs/results.md), and the MCU must confirm
    RPM and ROLL: firmware without CFG RPM would cut 0.7 m/s to 0.18 m/s without saying so, and
    without CFG ROLL the starts stay slow."""
    import serial
    from .mcu_shell import BOOTSEL_BAUD, find_port

    if baud == BOOTSEL_BAUD:
        raise ValueError("1200 baud reboots an RP2350 into its bootloader.")
    link = serial.Serial(find_port(port), baud, timeout=0)
    loop = dict(SPEED_LOOP_SETTINGS)
    settings = [f"CFG MINTURN {MIN_TURN_PWM}", f"CFG MAX {MAX_PWM}", f"CFG CPR {counts_per_turn:g}"]
    if forward:
        loop.update(FORWARD_LOOP_SETTINGS)
    settings.extend(f"CFG {key} {value:g}" for key, value in loop.items())
    if forward:
        settings.extend((f"CFG MINDRIVE {FORWARD_MINDRIVE}", f"CFG RPM {FORWARD_MAX_RPM}",
                         f"CFG MINTURN {FORWARD_MINTURN}", f"CFG ROLL {FORWARD_ROLL:g}"))
    settings.extend(extra_settings)          # --cfg KEY=VALUE
    settings.append("CFG CLOSED 1")
    for setting in settings:
        link.write((setting + "\n").encode("ascii"))
        link.flush()
        sleep(0.15)
    link.reset_input_buffer()
    link.write(b"CFG\n")
    link.flush()
    sleep(0.3)
    reply = link.read(link.in_waiting).decode("ascii", errors="replace")
    wanted = ["CLOSED=1"] + ([f"RPM={FORWARD_MAX_RPM}", f"ROLL={FORWARD_ROLL:.2f}"]
                             if forward else [])
    for text in wanted:
        if text not in reply:
            link.close()
            raise RuntimeError(f"The MCU did not confirm {text}: flash the current "
                               "firmware/mcu_link_test first.")
    return link
