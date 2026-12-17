"""
Hand position tracker — DFRobot SEN0628 Gravity RP2040 8x8 Matrix LiDAR (SKU: SEN0628)
No firmware needed: sensors stream data over USB-C out of the box at 115200 baud.

Serial ports:
  Sensor X  ->  /dev/ttyACM0   (YZ wall, measures X depth)
  Sensor Z  ->  /dev/ttyACM1   (XY ceiling, measures Z depth)
  Sensor Y  ->  /dev/ttyACM2   (XZ wall, measures Y depth)

USB output format (sensor firmware V1.3):
  Y0: d0,d1,d2,d3,d4,d5,d6,d7,
  Y1: d0,d1,...
  ...
  Y7: d0,d1,...
  (blank line between frames)

Values are in mm. Invalid = 4000 (firmware V1.3+).

Box dimensions:
  X: 34.0"  Y: 35.0"  Z: 32.5"

Sensor mount positions (sensor centre on its wall, inches):
  SX at x=0    wall: sensor centre at (y=18.5, z=16.25)
  SY at y=0    wall: sensor centre at (x=15.5, z=18.5 )
  SZ at z=32.5 wall: sensor centre at (x=17.0,  y=16.25)

Install: pip install pyserial
Run:     python hand_tracker.py
"""

import serial
import threading
import math
import time
from dataclasses import dataclass, field
from typing import Optional

# ── Box geometry (inches) ─────────────────────────────────────────────────────
BOX_X = 34.0
BOX_Y = 35.0
BOX_Z = 32.5

# ── SEN0628 constants ─────────────────────────────────────────────────────────
GRID        = 8
FOV_DEG     = 43.6                    # 60° H and 60° V per datasheet
DEG_PER_PIX = FOV_DEG / GRID         # 7.5° per pixel
CENTER_PIX  = (GRID - 1) / 2.0       # 3.5

INVALID_MM  = 4000                    # V1.3 firmware marks invalid as exactly 4000
MIN_DIST_MM = 20
MAX_DIST_MM = INVALID_MM - 1         # 3999 mm max valid

TOP_N       = 6                       # how many closest pixels to centroid-average

# ── Serial config ─────────────────────────────────────────────────────────────
PORTS = {
    "X": "/dev/ttyACM0",
    "Y": "/dev/ttyACM2",
    "Z": "/dev/ttyACM1",
}
BAUD = 115200

# ── Sensor wall-mount offsets (inches) ───────────────────────────────────────
MOUNT = {
    "X": (18.5,  16.25),   # (y, z) of sensor centre on the x=0 face
    "Y": (15.5,  18.5),    # (x, z) of sensor centre on the y=0 face
    "Z": (17.0,  16.25),   # (x, y) of sensor centre on the z=BOX_Z face
}


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Frame:
    """One complete 8×8 frame (64 distances in mm, row-major, row 0 = top)."""
    dist: list
    ts: float = field(default_factory=time.monotonic)

    def best(self, n=TOP_N):
        """Return up to n valid (row, col, mm) tuples, sorted closest-first."""
        valid = [
            (i // GRID, i % GRID, d)
            for i, d in enumerate(self.dist)
            if MIN_DIST_MM <= d < INVALID_MM
        ]
        valid.sort(key=lambda t: t[2])
        return valid[:n]


@dataclass
class HandPos:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    conf: float = 0.0
    ts: float = field(default_factory=time.monotonic)

    def __str__(self):
        age_ms = (time.monotonic() - self.ts) * 1000
        return (f"X={self.x:6.2f}\"  Y={self.y:6.2f}\"  Z={self.z:6.2f}\"  "
                f"conf={self.conf:.2f}  age={age_ms:.0f}ms")


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────────────────────────────────────────

def mm_to_in(mm):
    return mm / 25.4

def pix_offset(pix, depth_in):
    """
    Convert fractional pixel index + depth to signed lateral offset (inches).
    Positive = right or down in the sensor's own frame.
    """
    angle = (pix - CENTER_PIX) * DEG_PER_PIX
    return depth_in * math.tan(math.radians(angle))


def extract(axis, frame):
    """
    From one sensor frame return (depth_in, col_off_in, row_off_in, conf) or None.

    SEN0628 pixel layout (looking INTO the sensor from the scene side):
      col 0 = left,  col 7 = right
      row 0 = top,   row 7 = bottom
    """
    best = frame.best()
    if not best:
        return None

    # Inverse-distance weighted centroid
    total_w = row_w = col_w = dist_w = 0.0
    for row, col, mm in best:
        w = 1.0 / max(mm, 1.0)
        total_w += w
        row_w   += w * row
        col_w   += w * col
        dist_w  += w * mm

    c_row  = row_w  / total_w
    c_col  = col_w  / total_w
    depth  = mm_to_in(dist_w / total_w)

    col_off = pix_offset(c_col, depth)
    row_off = pix_offset(c_row, depth)
    conf    = min(1.0, len(best) / TOP_N)

    return depth, col_off, row_off, conf


def fuse(frames):
    """
    Weighted fusion of readings from all three sensors.

    Coordinate mapping (sensor looking INTO the box):

      SX (facing +X from x=0 wall):
        depth  -> hand X
        col+   -> +Y  (right when looking along +X)
        row+   -> -Z  (down in sensor frame = toward floor)

      SY (facing +Y from y=0 wall):
        depth  -> hand Y
        col+   -> +X  (right when looking along +Y)
        row+   -> -Z  (down in sensor frame = toward floor)

      SZ (facing -Z from z=BOX_Z ceiling):
        depth  -> distance from ceiling, hand Z = BOX_Z - depth
        col+   -> +X  (right when looking down)
        row+   -> +Y  (away from you when looking down)
    """
    xs, ys, zs, confs = [], [], [], []

    for axis, frame in frames.items():
        if frame is None:
            continue
        r = extract(axis, frame)
        if r is None:
            continue
        depth, col_off, row_off, conf = r
        m = MOUNT[axis]

        if axis == "X":
            xs.append((depth,           conf))
            ys.append((m[0] + col_off,  conf))
            zs.append((m[1] - row_off,  conf))

        elif axis == "Y":
            xs.append((m[0] + col_off,  conf))
            ys.append((depth,           conf))
            zs.append((m[1] - row_off,  conf))

        elif axis == "Z":
            xs.append((m[0] + col_off,  conf))
            ys.append((m[1] + row_off,  conf))
            zs.append((BOX_Z - depth,   conf))

        confs.append(conf)

    def wavg(pairs):
        if not pairs:
            return 0.0
        tw = sum(c for _, c in pairs)
        if tw == 0:
            return sum(v for v, _ in pairs) / len(pairs)
        return sum(v * c for v, c in pairs) / tw

    return HandPos(
        x    = max(0.0, min(BOX_X, wavg(xs))),
        y    = max(0.0, min(BOX_Y, wavg(ys))),
        z    = max(0.0, min(BOX_Z, wavg(zs))),
        conf = sum(confs) / len(confs) if confs else 0.0,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Serial reader — parses SEN0628 USB output
# ─────────────────────────────────────────────────────────────────────────────

class SensorReader:
    """
    Reads the SEN0628 USB stream line by line and assembles 8×8 frames.

    Line format:   Y0: 320,315,318,400,410,395,380,405,
    8 such lines = one frame.
    """

    def __init__(self, axis, port):
        self.axis   = axis
        self.port   = port
        self._latest = None
        self._lock   = threading.Lock()
        self._running = False
        self._row_buf = []    # accumulates rows until we have a full frame

    def start(self):
        self._running = True
        t = threading.Thread(target=self._loop, daemon=True, name=f"sen-{self.axis}")
        t.start()

    def stop(self):
        self._running = False

    def latest(self):
        with self._lock:
            return self._latest

    def _loop(self):
        while self._running:
            try:
                with serial.Serial(self.port, BAUD, timeout=2.0) as ser:
                    print(f"[{self.axis}] Connected on {self.port}")
                    while self._running:
                        line = ser.readline()
                        if line:
                            self._parse(line)
            except serial.SerialException as e:
                print(f"[{self.axis}] {e} — retrying in 2 s")
                time.sleep(2.0)

    def _parse(self, raw):
        try:
            line = raw.decode("ascii", errors="ignore").strip()
        except Exception:
            return

        if not line or ":" not in line:
            return

        # "Y0: 320,315,..." — ignore the label, take everything after ":"
        _, _, data = line.partition(":")
        try:
            vals = [float(v) for v in data.split(",") if v.strip()]
        except ValueError:
            return

        if len(vals) != GRID:
            return

        self._row_buf.append(vals)

        if len(self._row_buf) == GRID:
            flat = [self._row_buf[r][c]
                    for r in range(GRID)
                    for c in range(GRID)]
            with self._lock:
                self._latest = Frame(dist=flat)
            self._row_buf = []


# ─────────────────────────────────────────────────────────────────────────────
# HandTracker
# ─────────────────────────────────────────────────────────────────────────────

class HandTracker:
    """
    Coordinates three SensorReaders and continuously fuses them.

    Usage:
        tracker = HandTracker()
        tracker.start()
        pos = tracker.position()   # HandPos(.x .y .z .conf)
        tracker.stop()
    """

    def __init__(self):
        self._readers = {ax: SensorReader(ax, port) for ax, port in PORTS.items()}
        self._pos     = HandPos()
        self._lock    = threading.Lock()
        self._running = False

    def start(self):
        for r in self._readers.values():
            r.start()
        self._running = True
        t = threading.Thread(target=self._fuse_loop, daemon=True, name="fuse")
        t.start()
        print("HandTracker running. Ctrl-C to stop.\n")

    def stop(self):
        self._running = False
        for r in self._readers.values():
            r.stop()

    def position(self):
        with self._lock:
            return self._pos

    def _fuse_loop(self):
        while self._running:
            frames = {ax: r.latest() for ax, r in self._readers.items()}
            pos = fuse(frames)
            with self._lock:
                self._pos = pos
            time.sleep(0.02)   # ~50 Hz fusion


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tracker = HandTracker()
    tracker.start()

    print(f"Box: {BOX_X}\" W × {BOX_Y}\" D × {BOX_Z}\" H")
    print(f"Ports:  X={PORTS['X']}   Y={PORTS['Y']}   Z={PORTS['Z']}\n")

    try:
        while True:
            print(f"\r{tracker.position()}", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nStopped.")
        tracker.stop()
