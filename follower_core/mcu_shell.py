#!/usr/bin/env python3
"""Send lines to the MCU and print what comes back. Non-interactive.

A diagnostic for the USB link itself: it names the port it chose, shows every
byte in both directions with timestamps, and never guesses a motion command.

    ./venv/bin/python mcu_shell.py PING "LED 1" "BLINK 3"
    ./venv/bin/python mcu_shell.py --listen 10        # listen only, send nothing

Motion commands are refused unless --allow-motion is given, because a "V ..."
line sent to firmware that drives motors will move the robot. Lift the wheels
off the ground before using that flag.

--spin-counts N measures encoder counts per wheel turn without counting turns by eye.
Put a mark on the wheel, run this, and see where the mark ends up:

    ./venv/bin/python mcu_shell.py --allow-motion --spin-counts 59400

The wheel runs open loop until an encoder has counted N, then stops. If you chose N as
5 turns' worth and the mark ends exactly where it began, counts per turn = N / 5; if it
ends x turns past the mark, counts per turn = N / (5 + x). The motor command is re-sent
every 20 ms with a 400 ms deadline, so the wheel stops by itself if this program or the
cable dies. It also prints the steady speed over the last 70% of the run (counts/s, RPM,
m/s at the rim): run it at --duty 100 for the wheel's top speed at the supply voltage in
use, with the wheels off the ground and a --spin-counts of a few turns' worth.

--hold-turn OMEGA is the bench test of the MCU's wheel-speed loop (firmware with CFG CLOSED).
It turns in place like the follower, re-sending V every 50 ms, and prints the wanted and
measured speed of each wheel and the duty twice a second. Wheels lifted first:

    ./venv/bin/python mcu_shell.py --allow-motion --hold-turn 0.2 --closed-loop
    ./venv/bin/python mcu_shell.py --allow-motion --hold-turn 0.2            # open loop

It stops after --seconds, on Ctrl-C, or when the loop reports a fault.

--hold-forward V does the same for forward speed (m/s), for the forward follower: it needs
--closed-loop, pushes the MINDRIVE 35 and RPM 200 the follower pushes, and checks the MCU
confirms them. Wheels lifted first, and the 12 V motor supply on (USB power alone runs the motors
at the wrong voltage). V 0.3 should read about 14,200 counts/s on both wheels (left positive,
the right sign as ESR gives it); 0.5 about 23,700:

    ./venv/bin/python mcu_shell.py --allow-motion --closed-loop --hold-forward 0.3

--find-breakaway measures the least duty that starts the wheels turning in place from rest, on
the floor, which is the number CFG MINTURN (the duty of a start's first tick) and CFG KICK should
be at. Put the robot on the floor with clear space around it: it turns a little on each try.

    ./venv/bin/python mcu_shell.py --allow-motion --find-breakaway --trials 5

Each try raises the duty from 20 in steps of 3 (--max-duty stops it), applying each for 0.3 s from
a standstill, until both wheels keep turning (150 counts in the second half of the 0.3 s: the first
counts can be gear backlash and a flexing tyre, not rotation), then rests. Directions alternate.
It prints each wheel's breakaway duty per try, then the minimum, median and maximum, and a
suggested MINTURN and KICK to try with --hold-turn --set. The MCU's CFG values are put back
afterwards.

--duty-sweep runs one wheel at duties from 5% up to 100% of CFG MAX, lowest first, and prints
the steady speed at each: where the wheel starts, how speed rises with duty, and how much it
scatters. It is how the duty settings are measured. Wheels lifted; --channel 3 for the right:

    ./venv/bin/python mcu_shell.py --allow-motion --duty-sweep --channel 4
    ./venv/bin/python mcu_shell.py --allow-motion --duty-sweep --channel 3

"""

import argparse
import re
import sys
from time import monotonic, sleep

import serial
from serial.tools import list_ports

from .mcu_link import (COUNTS_PER_TURN, FORWARD_MAX_RPM, FORWARD_MINDRIVE, HARD_MAX_V, SET_KEYS,
                      parse_set)

# Raspberry Pi vendor ID, used by RP2040/RP2350 USB CDC; SparkFun ships its own.
KNOWN_VENDORS = (0x2E8A, 0x1B4F)
# Opening a Pico-family CDC port at 1200 baud reboots it into the UF2
# bootloader. Never let that be chosen by accident.
BOOTSEL_BAUD = 1200


def find_port(explicit=None):
    """The explicit port, else the single plausible MCU, else fail with the list."""
    ports = list(list_ports.comports())
    if explicit:
        return explicit
    candidates = [p for p in ports if p.vid in KNOWN_VENDORS]
    if not candidates:
        candidates = [p for p in ports if "ACM" in p.device or "USB" in p.device]
    if len(candidates) == 1:
        chosen = candidates[0]
        print(f"port: {chosen.device}  ({chosen.manufacturer} {chosen.product})", file=sys.stderr)
        return chosen.device
    listing = "\n".join(f"  {p.device}  {p.description}" for p in ports) or "  (none)"
    raise SystemExit(f"Cannot pick a port automatically. Use --port. Found:\n{listing}")


def drain(link, seconds, label):
    """Read for a fixed window and print whatever arrived, line by line."""
    data = bytearray()
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        chunk = link.read(4096)
        if chunk:
            data.extend(chunk)
    if not data:
        print(f"  [{label}] (nothing)")
        return
    for line in data.decode("utf-8", errors="replace").splitlines():
        print(f"  [{label}] {line}")


E_REPLY = re.compile(rb"OK E L=(-?\d+) R=(-?\d+)\r?\n")
SPIN_POLL_S = 0.02          # how often --spin-counts reads the encoders
SPIN_DEADLINE_MS = 400      # each M command makes the MCU stop this long after the last one
SPIN_STALL_S = 3.0          # give up if the encoders have not moved by this time
SPIN_STALL_COUNTS = 20
WHEEL_RADIUS_M = 0.0375


def read_counts(link, timeout=0.5, clock=monotonic):
    """Ask for the encoder counts. Returns (left, right), or None if no complete reply
    arrives in time. Waits for the whole line, so a half-received reply is never used."""
    link.write(b"E\n")
    link.flush()
    data = b""
    deadline = clock() + timeout
    while clock() < deadline:
        data += link.read(256)
        match = E_REPLY.search(data)
        if match:
            return int(match.group(1)), int(match.group(2))
    return None


S_REPLY = re.compile(rb"OK S closed=(\d) fault=(\d) tgtL=(-?\d+) tgtR=(-?\d+) "
                     rb"meaL=(-?\d+) meaR=(-?\d+) dutyL=(-?\d+) dutyR=(-?\d+)"
                     rb"(?: ticksL=(-?\d+) ticksR=(-?\d+))?\r?\n")
HOLD_PERIOD_S = 0.05            # --hold-turn re-sends V this often (the MCU stops after 400 ms)
HOLD_STATUS_S = 0.25            # and asks for the speed-loop status this often
HOLD_MAX_OMEGA = 1.6            # the follower's own hard limit (human_drive.HARD_MAX_OMEGA)
HOLD_MAX_SECONDS = 30.0
# What --hold-forward pushes before it drives, as human_drive.open_link does.
HOLD_FORWARD_SETTINGS = (f"CFG MINDRIVE {FORWARD_MINDRIVE}", f"CFG RPM {FORWARD_MAX_RPM}")


def read_status(link, timeout=0.15, clock=monotonic):
    """Ask for the speed-loop status. Returns (closed, fault, tgtL, tgtR, meaL, meaR, dutyL,
    dutyR) as ints, or None if no complete reply arrives in time."""
    link.write(b"S\n")
    link.flush()
    data = b""
    deadline = clock() + timeout
    while clock() < deadline:
        data += link.read(256)
        match = S_REPLY.search(data)
        if match:
            return tuple(int(group) for group in match.groups()[:8])
    return None


def hold_turn(link, omega, seconds, report=print, clock=monotonic, nap=sleep, v=0.0):
    """Turn in place at `omega` rad/s (and drive at `v` m/s, for --hold-forward) for `seconds`, as
    the Pi's follower would send it, and report the speed loop's status every HOLD_STATUS_S.
    Stops early on a fault. Always sends stops on the way out. Returns the list of statuses.
    Raises if the status replies stop."""
    statuses = []
    began = clock()
    next_status = 0.0
    try:
        while True:
            elapsed = clock() - began
            if elapsed >= seconds:
                break
            link.write(f"V {v:.3f} {omega:.3f}\n".encode("ascii"))
            link.flush()
            if elapsed >= next_status:
                next_status = elapsed + HOLD_STATUS_S
                status = read_status(link)
                if status is None:
                    raise RuntimeError("No reply to S: is this firmware new enough?")
                statuses.append(status)
                closed, fault, tgt_l, tgt_r, mea_l, mea_r, duty_l, duty_r = status
                report(f"t={elapsed:4.2f}  target {tgt_l:6d}/{tgt_r:6d}  measured "
                       f"{mea_l:6d}/{mea_r:6d} counts/s  duty {duty_l:4d}/{duty_r:4d}"
                       f"{'  FAULT' if fault else ''}")
                if fault:
                    break
            nap(HOLD_PERIOD_S)
    finally:
        for _ in range(3):
            link.write(b"X\n")
            link.flush()
    return statuses


                                # own limit is 1.5 s)


SWEEP_PERCENTS = (5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100)
SWEEP_SECONDS = 0.8             # how long each duty is held
SWEEP_REST_S = 0.6              # and how long the wheel rests between them
SWEEP_MIN_COUNTS = 20           # fewer counts than this over a whole run is "no motion"


def duty_sweep(link, channel, percents=SWEEP_PERCENTS, seconds=SWEEP_SECONDS, max_pwm=170,
               report=print, clock=monotonic, nap=sleep):
    """Run one wheel open loop at each duty percent (of CFG MAX), lowest first, and report the
    steady speed at each: where it starts turning, how speed grows with duty, and how it
    scatters. Every duty is held for `seconds`; the speed is read from the last 70% of that.
    Always sends stops. Returns a list of (percent, duty, counts_per_second or None)."""
    results = []
    try:
        for percent in percents:
            duty = round(percent * max_pwm / 100)
            start = read_counts(link, clock=clock)
            if start is None:
                raise RuntimeError("No reply to E: is this the right port and firmware?")
            began = clock()
            marks = []
            next_send = 0.0
            while True:
                elapsed = clock() - began
                if elapsed >= seconds:
                    break
                if elapsed >= next_send:
                    link.write(f"M {channel} {percent} 400\n".encode("ascii"))
                    link.flush()
                    next_send = elapsed + 0.1
                if not marks and elapsed >= 0.3 * seconds:
                    marks.append((elapsed, read_counts(link, clock=clock)))
                nap(0.02)
            end = read_counts(link, clock=clock)
            for _ in range(3):
                link.write(b"X\n")
                link.flush()
            if marks and marks[0][1] is not None and end is not None:
                (t1, mid), t2 = marks[0], clock() - began
                moved = max(abs(end[0] - start[0]), abs(end[1] - start[1]))
                change = max(abs(end[0] - mid[0]), abs(end[1] - mid[1]))
                rate = change / (t2 - t1) if t2 > t1 and moved >= SWEEP_MIN_COUNTS else None
            else:
                rate = None
            if rate is None:
                report(f"duty {duty:3d}/{max_pwm} ({percent:3d}%):  no motion")
            else:
                rpm, metres_per_second = wheel_speed(rate)
                report(f"duty {duty:3d}/{max_pwm} ({percent:3d}%):  {rate:7.0f} counts/s = "
                       f"{rpm:5.1f} RPM = {metres_per_second:.3f} m/s")
            results.append((percent, duty, rate))
            nap(SWEEP_REST_S)
    finally:
        for _ in range(3):
            link.write(b"X\n")
            link.flush()
    return results


BREAKAWAY_START_DUTY = 20
BREAKAWAY_STEP_DUTY = 3
BREAKAWAY_HOLD_S = 0.3            # each duty is applied this long, from a standstill
BREAKAWAY_REST_S = 0.5            # and the wheels rest this long before the next
# A wheel has broken away when it keeps turning: this many counts in the second half of the hold
# (150 counts is 5 degrees of wheel turn in 0.15 s). The first counts of a push can be gear
# backlash and a tyre flexing under torque, with the wheel not really turning; the first version of
# this test counted 60 in all and called every start "duty 20".
BREAKAWAY_RUN_COUNTS = 150
BREAKAWAY_MAX_DUTY = 120
CONFIG_REPLY = re.compile(rb"OK CFG MINTURN=(\d+) .*?SLEW=(\d+) CLOSED=(\d)")


def read_config(link, timeout=0.6, clock=monotonic):
    """(MINTURN, SLEW, CLOSED) as the MCU reports them, or None if no complete reply arrives."""
    link.write(b"CFG\n")
    link.flush()
    data = b""
    deadline = clock() + timeout
    while clock() < deadline:
        data += link.read(512)
        match = CONFIG_REPLY.search(data)
        if match:                      # each number is followed by the next key: none is cut off
            return tuple(int(group) for group in match.groups())
    return None


def find_breakaway(link, trials=5, max_duty=BREAKAWAY_MAX_DUTY, report=print, clock=monotonic,
                   nap=sleep):
    """Find the least duty that starts each wheel turning in place from a standstill.

    Open loop: CFG MINTURN is set to the test duty and "V 0 +-0.01" applies it (the floor for a
    pure turn is MINTURN, and the 0.01 rad/s adds under one duty step), with a fast slew limit so
    the duty is there at once. Each step starts from rest. The duty goes up in steps until both
    wheels have kept turning (BREAKAWAY_RUN_COUNTS in the second half of the hold), then the
    wheels rest; the direction flips each try.
    The MCU's settings are put back, and stops sent, however it ends. Returns a list of
    (left_duty_or_None, right_duty_or_None), one per try; None = did not move by max_duty."""
    original = read_config(link, clock=clock)
    if original is None:
        raise RuntimeError("No reply to CFG: is this the right port and firmware?")
    results = []
    try:
        for command in ("CFG CLOSED 0", "CFG SLEW 5000"):
            link.write((command + "\n").encode("ascii"))
            link.flush()
            nap(0.1)
        for trial in range(1, trials + 1):
            sign = 1 if trial % 2 else -1                     # left, then right, then left ...
            found = [None, None]
            before = read_counts(link, clock=clock)
            if before is None:
                raise RuntimeError("No reply to E: is this the right port and firmware?")
            duty = BREAKAWAY_START_DUTY
            while duty <= max_duty and None in found:
                link.write(f"CFG MINTURN {duty}\n".encode("ascii"))
                link.flush()
                nap(0.05)
                began = clock()
                middle = None
                while clock() - began < BREAKAWAY_HOLD_S:
                    link.write(f"V 0.000 {0.01 * sign:.3f}\n".encode("ascii"))
                    link.flush()
                    nap(0.05)
                    if middle is None and clock() - began >= BREAKAWAY_HOLD_S / 2:
                        middle = read_counts(link, clock=clock)
                end = read_counts(link, clock=clock)
                for _ in range(3):
                    link.write(b"X\n")
                    link.flush()
                if middle is None or end is None:
                    raise RuntimeError("Lost the encoder replies; stopping.")
                for wheel in (0, 1):
                    if found[wheel] is None and abs(end[wheel] - middle[wheel]) >= \
                            BREAKAWAY_RUN_COUNTS:
                        found[wheel] = duty
                nap(BREAKAWAY_REST_S)
                duty += BREAKAWAY_STEP_DUTY
            results.append(tuple(found))
            side = "left" if sign > 0 else "right"
            report(f"try {trial} (turning {side}): left wheel {_duty_text(found[0], max_duty)}, "
                   f"right wheel {_duty_text(found[1], max_duty)}")
    finally:
        for _ in range(3):
            link.write(b"X\n")
            link.flush()
        minturn, slew, closed = original
        for command in (f"CFG MINTURN {minturn}", f"CFG SLEW {slew}", f"CFG CLOSED {closed}"):
            link.write((command + "\n").encode("ascii"))
            link.flush()
            nap(0.1)
    return results


def _duty_text(duty, max_duty):
    return f"duty {duty}" if duty is not None else f"no motion up to duty {max_duty}"


def summarise_breakaway(results, report=print):
    """Print the minimum, median and maximum breakaway duty of each wheel and a suggested
    MINTURN (a typical start) and KICK (the worst seen, plus a margin)."""
    values = []
    for index, name in ((0, "left"), (1, "right")):
        found = sorted(r[index] for r in results if r[index] is not None)
        missed = sum(r[index] is None for r in results)
        if found:
            report(f"{name} wheel: min {found[0]}, median {found[len(found) // 2]}, "
                   f"max {found[-1]} (did not move in {missed} of {len(results)} tries)")
            values.append(found)
        else:
            report(f"{name} wheel: never moved")
    if not values:
        return None
    typical = max(v[len(v) // 2] for v in values)
    worst = max(v[-1] for v in values)
    report(f"suggested: --set MINTURN={typical} --set KICK={min(worst + 5, 220)}  (a typical "
           f"start, and the worst one seen plus a margin); try them with --hold-turn 1.0")
    return typical, min(worst + 5, 220)


def steady_rate(trace, target):
    """Counts per second once the wheel is up to speed, from (seconds, counts moved) samples.

    The first 30% of the run is skipped: it is the ramp, and the speed that matters is the
    steady one. None if too little of the run is left to give a rate."""
    steady = [(t, moved) for t, moved in trace if moved >= 0.3 * target]
    if len(steady) < 2 or steady[-1][0] <= steady[0][0]:
        return None
    return (steady[-1][1] - steady[0][1]) / (steady[-1][0] - steady[0][0])


def wheel_speed(counts_per_second, counts_per_turn=COUNTS_PER_TURN):
    """(RPM, metres per second at the wheel rim) for an encoder rate."""
    rpm = counts_per_second / counts_per_turn * 60.0
    return rpm, rpm / 60.0 * 2 * 3.141592653589793 * WHEEL_RADIUS_M


def spin_to_counts(link, channel, target, duty, max_seconds, clock=monotonic, nap=sleep,
                   trace=None):
    """Drive one motor channel open loop until an encoder has counted `target` more counts.

    Returns ((left_start, left_final), (right_start, right_final)). Whichever encoder
    moves is the one that counts, so no assumption is made about which channel is which
    side. Always sends stops on the way out. Raises if the encoders do not move, the
    replies stop, or max_seconds pass. If `trace` is a list, each reading is appended to it
    as (seconds since the start, counts moved), for steady_rate()."""
    start = read_counts(link)
    if start is None:
        raise RuntimeError("No reply to E: is this the right port and firmware?")
    began = clock()
    try:
        while True:
            elapsed = clock() - began
            if elapsed > max_seconds:
                raise RuntimeError(f"Gave up after {max_seconds:.0f} s without reaching "
                                   f"{target} counts.")
            link.write(f"M {channel} {duty} {SPIN_DEADLINE_MS}\n".encode("ascii"))
            link.flush()
            now = read_counts(link)
            if now is None:
                raise RuntimeError("Lost the encoder replies; stopping.")
            moved = max(abs(now[0] - start[0]), abs(now[1] - start[1]))
            if trace is not None:
                trace.append((clock() - began, moved))
            if moved >= target:
                break
            if elapsed > SPIN_STALL_S and moved < SPIN_STALL_COUNTS:
                raise RuntimeError("The encoders are not counting: the wheel is stalled, "
                                   "or the encoder is not connected.")
            nap(SPIN_POLL_S)
    finally:
        for _ in range(3):
            link.write(b"X\n")
            link.flush()
    nap(0.5)                                  # let the wheel finish moving
    final = read_counts(link)
    if final is None:
        raise RuntimeError("Stopped, but the final reading was lost; read E by hand.")
    return (start[0], final[0]), (start[1], final[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commands", nargs="*", help="Lines to send, in order.")
    parser.add_argument("--spin-counts", type=int, default=0, metavar="N",
                        help="Run one wheel until an encoder has counted N, then stop "
                             "(needs --allow-motion; see the top of this file).")
    parser.add_argument("--channel", type=int, default=4, choices=(1, 2, 3, 4),
                        help="Motor channel for --spin-counts (M3 is the right wheel, "
                             "M4 the left).")
    parser.add_argument("--duty", type=int, default=50,
                        help="Percent duty for --spin-counts, 10 to 100.")
    parser.add_argument("--max-seconds", type=float, default=120.0,
                        help="Longest --spin-counts may run.")
    parser.add_argument("--hold-turn", type=float, default=None, metavar="OMEGA",
                        help="Bench test of the speed loop: turn in place at OMEGA rad/s, "
                             "printing the wanted and measured wheel speeds and the duty "
                             "(needs --allow-motion).")
    parser.add_argument("--hold-forward", type=float, default=None, metavar="V",
                        help="Bench test of forward speed: drive at V m/s (with --hold-turn "
                             "OMEGA, an arc), printing wheel speeds and duty (needs "
                             "--allow-motion and --closed-loop).")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="With --hold-turn or --hold-forward, set a speed-loop value for "
                             "this run, e.g. --set LOW=32 --set KI=0.002 (repeatable). "
                             f"Keys: {', '.join(SET_KEYS)}.")
    parser.add_argument("--find-breakaway", action="store_true",
                        help="On the floor, find the least duty that starts the wheels turning in "
                             "place from rest, a few times, and suggest CFG MINTURN and KICK "
                             "(needs --allow-motion; the robot turns a little).")
    parser.add_argument("--trials", type=int, default=5,
                        help="How many tries --find-breakaway makes, 1 to 20.")
    parser.add_argument("--max-duty", type=int, default=BREAKAWAY_MAX_DUTY,
                        help="The highest duty --find-breakaway tries, 30 to 170.")
    parser.add_argument("--duty-sweep", action="store_true",
                        help="Run one wheel at a series of duties, lowest first, and print the "
                             "steady speed at each (needs --allow-motion; --channel picks the "
                             "wheel). Finds where it starts and how speed rises with duty.")
    parser.add_argument("--sweep-seconds", type=float, default=SWEEP_SECONDS,
                        help="How long --duty-sweep holds each duty.")
    parser.add_argument("--max-pwm", type=int, default=170,
                        help="The MCU's CFG MAX, only to print duties for --duty-sweep.")
    parser.add_argument("--seconds", type=float, default=5.0,
                        help="How long --hold-turn runs.")
    parser.add_argument("--closed-loop", action="store_true",
                        help="With --hold-turn, switch the MCU's speed loop on (CFG CLOSED 1); "
                             "off otherwise.")
    parser.add_argument("--counts-per-turn", type=float, default=COUNTS_PER_TURN,
                        help="Encoder counts per wheel turn, to turn the measured rate into "
                             "RPM and m/s.")
    parser.add_argument("--port", default=None, help="Serial device; auto-detected when omitted.")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--listen", type=float, default=3.0,
                        help="Seconds to listen before sending, and after each command.")
    parser.add_argument("--allow-motion", action="store_true",
                        help="Permit V/motion commands. Lift the wheels first.")
    args = parser.parse_args()

    if args.baud == BOOTSEL_BAUD:
        raise SystemExit("Refusing 1200 baud: that reboots an RP2350 into its bootloader.")
    try:
        user_settings = [parse_set(text) for text in args.set]
    except ValueError as exc:
        raise SystemExit(f"--set: {exc}")
    if user_settings and args.hold_turn is None and args.hold_forward is None:
        raise SystemExit("--set needs --hold-turn or --hold-forward.")
    modes = {"--spin-counts": bool(args.spin_counts), "--find-breakaway": args.find_breakaway,
             "--duty-sweep": args.duty_sweep,
             "--hold-turn/--hold-forward": args.hold_turn is not None
             or args.hold_forward is not None}
    chosen = [name for name, on in modes.items() if on]
    if chosen and (len(chosen) > 1 or args.commands):
        raise SystemExit(f"{chosen[0]} runs alone; send everything else in a separate run.")
    if chosen and not args.allow_motion:
        raise SystemExit(f"Refusing {chosen[0]} without --allow-motion: it turns the wheels. "
                         "Lift them first (--find-breakaway: clear the floor around the robot).")
    if args.spin_counts and (args.spin_counts < 0 or not 10 <= args.duty <= 100
                             or args.max_seconds <= 0):
        raise SystemExit("--spin-counts must be positive, --duty 10 to 100, --max-seconds above 0.")
    if args.find_breakaway and not (1 <= args.trials <= 20 and 30 <= args.max_duty <= 170):
        raise SystemExit("--trials must be 1 to 20 and --max-duty 30 to 170.")
    if args.duty_sweep and not (0.2 <= args.sweep_seconds <= 3 and 50 <= args.max_pwm <= 220):
        raise SystemExit("--sweep-seconds must be 0.2 to 3 and --max-pwm 50 to 220.")
    if args.hold_forward is not None:
        if not args.closed_loop:
            raise SystemExit("--hold-forward needs --closed-loop: the open-loop duty map is far "
                             "too fast for the 3S LiPo.")
        if not 0 <= args.hold_forward <= HARD_MAX_V:
            raise SystemExit(f"--hold-forward must be from 0 to {HARD_MAX_V} m/s.")
    if chosen == ["--hold-turn/--hold-forward"]:
        if args.hold_turn is None:
            args.hold_turn = 0.0
        if not (abs(args.hold_turn) <= HOLD_MAX_OMEGA and 0 < args.seconds <= HOLD_MAX_SECONDS):
            raise SystemExit(f"--hold-turn must be within +-{HOLD_MAX_OMEGA} rad/s and "
                             f"--seconds above 0 and at most {HOLD_MAX_SECONDS:.0f}.")
    for command in args.commands:
        # V is a velocity command; M drives one motor channel open loop. Both
        # can turn a wheel, so both are behind the same gate.
        if command.strip().upper().startswith(("V", "M")) and not args.allow_motion:
            raise SystemExit(f"Refusing to send {command!r} without --allow-motion. "
                             "If the flashed firmware drives motors, this moves the robot.")

    port = find_port(args.port)
    link = serial.Serial(port, args.baud, timeout=0.2)
    try:
        sleep(0.4)
        link.reset_input_buffer()
        if args.find_breakaway:
            link.timeout = 0.01
            print(f"finding the breakaway duty, {args.trials} tries up to duty {args.max_duty}; "
                  "the robot turns a little each time; Ctrl-C stops it")
            summarise_breakaway(find_breakaway(link, args.trials, args.max_duty))
            return
        if args.duty_sweep:
            link.timeout = 0.01
            print(f"sweeping channel {args.channel} from duty "
                  f"{round(SWEEP_PERCENTS[0] * args.max_pwm / 100)} to {args.max_pwm}, "
                  f"{args.sweep_seconds} s each; Ctrl-C stops it")
            duty_sweep(link, args.channel, seconds=args.sweep_seconds, max_pwm=args.max_pwm)
            return
        if args.hold_turn is not None:
            link.timeout = 0.01
            forward_settings = HOLD_FORWARD_SETTINGS if args.hold_forward is not None else ()
            for setting in (f"CFG CPR {args.counts_per_turn:g}", *forward_settings,
                            *user_settings, f"CFG CLOSED {int(args.closed_loop)}", "CFG"):
                link.write((setting + "\n").encode("ascii"))
                link.flush()
                sleep(0.15)
            reply = link.read(4096).decode("ascii", errors="replace").strip()
            print(reply)
            if args.hold_forward is not None and f"RPM={FORWARD_MAX_RPM}" not in reply:
                raise SystemExit(f"The MCU did not confirm CFG RPM {FORWARD_MAX_RPM}: flash the "
                                 "current firmware/mcu_link_test first.")
            what = (f"driving at {args.hold_forward} m/s and turning at {args.hold_turn} rad/s"
                    if args.hold_forward is not None else f"turning at {args.hold_turn} rad/s")
            print(f"{what} for {args.seconds} s, "
                  f"{'closed' if args.closed_loop else 'open'} loop; Ctrl-C stops it")
            hold_turn(link, args.hold_turn, args.seconds, v=args.hold_forward or 0.0)
            return
        if args.spin_counts:
            link.timeout = 0.01                # short reads, so the loop keeps its 50 Hz
            trace = []
            left, right = spin_to_counts(link, args.channel, args.spin_counts, args.duty,
                                         args.max_seconds, trace=trace)
            for name, (before, after) in (("left", left), ("right", right)):
                print(f"{name:>5}: {before} -> {after}  (change {after - before:+d})")
            moved = max(abs(left[1] - left[0]), abs(right[1] - right[0]))
            print(f"target {args.spin_counts}, counted {moved}, "
                  f"{moved - args.spin_counts} past the target")
            rate = steady_rate(trace, args.spin_counts)
            if rate is None:
                print("Too short a run to give a speed: use a larger --spin-counts.")
            else:
                rpm, metres_per_second = wheel_speed(rate, args.counts_per_turn)
                print(f"at {args.duty}% duty, no load: {rate:.0f} counts/s = {rpm:.1f} RPM = "
                      f"{metres_per_second:.3f} m/s at the rim ({args.counts_per_turn} counts "
                      f"per turn)")
            print("Now look at the mark on the wheel: counts per turn = target / turns made "
                  "(whole turns plus the part past the mark).")
            return
        drain(link, args.listen, "passive")
        for command in args.commands:
            payload = (command.rstrip("\r\n") + "\n").encode("utf-8")
            print(f"> {command}")
            link.write(payload)
            link.flush()
            drain(link, args.listen, "reply")
    finally:
        link.close()


if __name__ == "__main__":
    main()
