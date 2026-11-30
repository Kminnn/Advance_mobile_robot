"""Run only the vendor Hailo Python binding in the Pi's system Python ABI."""
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import sys

import numpy as np


def read_frame(stream):
    header = stream.read(8)
    if not header:
        return None
    height, width = struct.unpack("!II", header)
    pixels = stream.read(height * width * 3)
    return np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)


class HailoDetector:
    def __init__(self, hef):
        receive, send = os.pipe()
        self.results = os.fdopen(receive, "rb", buffering=0)
        try:
            self.worker = subprocess.Popen(
                ["/usr/bin/python3", "-E", str(Path(__file__).resolve()), str(hef), str(send)],
                stdin=subprocess.PIPE, pass_fds=(send,))
        except OSError:
            self.results.close()
            raise
        finally:
            os.close(send)
        try:
            self._result(30)
        except BaseException:
            self.close()
            raise

    def _result(self, timeout):
        if not select.select([self.results], [], [], timeout)[0]:
            raise RuntimeError("Hailo inference timed out")
        line = self.results.readline()
        if not line:
            raise RuntimeError("Hailo SDK process exited; see its error above")
        return json.loads(line)

    def detect(self, frame):
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Expected an 8-bit BGR image for Hailo")
        height, width = frame.shape[:2]
        self.worker.stdin.write(struct.pack("!II", height, width))
        self.worker.stdin.write(np.ascontiguousarray(frame).data)
        self.worker.stdin.flush()
        return np.asarray(self._result(2.0), dtype=np.float32).reshape(-1, 5)

    def close(self):
        try:
            try:
                self.worker.stdin.close()
            except BrokenPipeError:
                pass
            self.worker.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait()
        finally:
            self.results.close()


def run_worker(hef, fd):
    from follower_core.person_target import HailoPersonDetector
    detector = HailoPersonDetector(hef)
    try:
        with os.fdopen(fd, "w", buffering=1) as output:
            print("true", file=output)
            while (frame := read_frame(sys.stdin.buffer)) is not None:
                print(json.dumps(detector.detect(frame).tolist()), file=output)
    finally:
        detector.close()


if __name__ == "__main__":
    run_worker(sys.argv[1], int(sys.argv[2]))
