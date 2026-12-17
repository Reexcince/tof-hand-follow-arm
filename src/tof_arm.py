#!/usr/bin/env python3
"""
ToF → uFactory Lite 6 Controller
==================================
Three DFRobot SEN0628 8×8 ToF sensors stream ASCII over USB-serial.
Each sensor outputs lines like:
    y0:4000,4000,312,400,...\r\n
    y1:...\r\n
    ...
    y7:...\r\n
4000 = out of range (treated as invalid).

Box coordinate system (inches):
  +X = 0→34"   +Y = 0→35"   +Z = 0(floor)→32.5"(ceiling)

Sensors:
  X  /dev/ttyACM0  mount (16, 0,    18.5)   faces +Y
  Y  /dev/ttyACM1  mount (0,  15.5, 18.5)   faces +X
  Z  /dev/ttyACM2  mount (16, 16,   30.75)  faces -Z (down)

Arm base (35, 15.5, 0) — J1=180° points -X — resting [180,0,0,0,0,0]

Joint limits:
  J1: 90–270°   J2: -90–0° (upper=J3 when J3>5°)   J3: 5–180°   J4-6: 0°
"""

import serial
import time
import math
import threading
import logging
import sys
from typing import Optional, List, Tuple

from xarm.wrapper import XArmAPI

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

ARM_IP         = "192.168.1.175"
MAX_VALID_MM   = 700        # sensor outputs 4000 for out-of-range; we also cap at 700
LOOP_HZ        = 10
JOINT_SPEED    = 50
JOINT_ACCEL    = 200
MOVE_THRESHOLD = 0.5

BOX_X, BOX_Y, BOX_Z = 34.0, 35.0, 32.5
ARM_BASE    = (35.0, 15.5, 0.0)
ARM_EXCL_IN = 6.0
MM_PER_IN   = 25.4
GRID        = 8

SENSORS = {
    "x": {
        "port":   "/dev/ttyACM0",
        "mount":  (16.0, 0.0, 18.5),
        "axis":   "y", "sign": +1,
        "h_axis": "x", "v_axis": "z",
        "flip_h": False, "flip_v": True,   # row 0 = top of sensor = high Z
    },
    "y": {
        "port":   "/dev/ttyACM1",
        "mount":  (0.0, 15.5, 18.5),
        "axis":   "x", "sign": +1,
        "h_axis": "y", "v_axis": "z",
        "flip_h": False, "flip_v": True,
    },
    "z": {
        "port":   "/dev/ttyACM2",
        "mount":  (16.0, 16.0, 30.75),
        "axis":   "z", "sign": +1,
        "h_axis": "x", "v_axis": "y",
        "flip_h": False, "flip_v": False,
    },
}

J1_MIN, J1_MAX = 90.0,  270.0
J2_MIN         = -90.0
J3_MIN, J3_MAX =  5.0,  180.0
RESTING_POSE   = [180.0, 0.0, 0.0, 0.0, 0.0, 0.0]
_AX   = {"x": 0, "y": 1, "z": 2}
_SPAN = {"x": BOX_X, "y": BOX_Y, "z": BOX_Z}

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s")
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Coordinate helpers
# ──────────────────────────────────────────────────────────────────────────────

def pixel_to_world(row: int, col: int, dist_mm: float, cfg: dict) -> tuple:
    h_t = (col + 0.5) / GRID
    v_t = (row + 0.5) / GRID
    if cfg["flip_h"]: h_t = 1.0 - h_t
    if cfg["flip_v"]: v_t = 1.0 - v_t

    coords = [0.0, 0.0, 0.0]
    coords[_AX[cfg["h_axis"]]] = h_t * _SPAN[cfg["h_axis"]]
    coords[_AX[cfg["v_axis"]]] = v_t * _SPAN[cfg["v_axis"]]
    si = _AX[cfg["axis"]]
    coords[si] = cfg["mount"][si] + cfg["sign"] * (dist_mm / MM_PER_IN)
    return tuple(coords)


def dist3(a, b) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ──────────────────────────────────────────────────────────────────────────────
# Sensor reader thread  — pure ASCII line parsing, no library needed
# ──────────────────────────────────────────────────────────────────────────────

class SensorReader(threading.Thread):
    """
    Reads the ASCII stream from one SEN0628 sensor.

    The sensor continuously outputs 8 lines per frame:
        y0:v0,v1,v2,v3,v4,v5,v6,v7,\r\n
        y1:v0,...\r\n
        ...
        y7:v0,...\r\n
    Values are in mm. 4000 = out of range.

    We assemble complete 8×8 grids and store the latest one.
    """

    def __init__(self, name: str, cfg: dict):
        super().__init__(daemon=True, name=f"sensor-{name}")
        self.sensor_name = name
        self.cfg         = cfg
        self._lock       = threading.Lock()
        self._grid: Optional[List[List[float]]] = None
        self._running    = False

    def start_reading(self):
        self._running = True
        self.start()

    def stop(self):
        self._running = False

    @property
    def latest_grid(self) -> Optional[List[List[float]]]:
        with self._lock:
            return self._grid

    def run(self):
        while self._running:
            try:
                self._read_loop()
            except Exception as exc:
                log.warning("[%s] %s — retrying in 2 s", self.sensor_name, exc)
                time.sleep(2)

    def _read_loop(self):
        ser = serial.Serial(self.cfg["port"], baudrate=115200, timeout=2.0)
        log.info("[%s] Opened %s", self.sensor_name, self.cfg["port"])

        nan = float("nan")
        pending: dict = {}   # row_index → [values]

        while self._running:
            raw = ser.readline()
            if not raw:
                continue

            try:
                line = raw.decode("ascii", errors="ignore").strip()
            except Exception:
                continue

            # Expected format: "y3:312,4000,450,..."
            if not line.startswith("y") or ":" not in line:
                continue

            try:
                row_str, vals_str = line.split(":", 1)
                row_idx = int(row_str[1:])          # 'y3' → 3
                vals = []
                for tok in vals_str.split(","):
                    tok = tok.strip()
                    if not tok:
                        continue
                    v = int(tok)
                    # 4000 = sensor out-of-range sentinel; also apply MAX_VALID_MM cap
                    vals.append(float(v) if 0 < v <= MAX_VALID_MM else nan)
                if len(vals) < GRID:
                    continue
                pending[row_idx] = vals[:GRID]
            except (ValueError, IndexError):
                continue

            # Once we have all 8 rows, publish the grid
            if len(pending) == GRID and all(i in pending for i in range(GRID)):
                grid = [pending[i] for i in range(GRID)]
                with self._lock:
                    self._grid = grid
                pending = {}

        ser.close()


# ──────────────────────────────────────────────────────────────────────────────
# 3-D centroid
# ──────────────────────────────────────────────────────────────────────────────

def compute_centroid(readers: dict) -> Optional[Tuple[float, float, float]]:
    wx = wy = wz = tw = 0.0
    for name, reader in readers.items():
        grid = reader.latest_grid
        if grid is None:
            continue
        cfg = SENSORS[name]
        for r in range(GRID):
            for c in range(GRID):
                d = grid[r][c]
                if d != d:      # NaN
                    continue
                px, py, pz = pixel_to_world(r, c, d, cfg)
                if not (0.0 <= px <= BOX_X and
                        0.0 <= py <= BOX_Y and
                        0.0 <= pz <= BOX_Z):
                    continue
                if dist3((px, py, pz), ARM_BASE) < ARM_EXCL_IN:
                    continue
                w = 1.0 / max(d, 1.0)
                wx += px * w; wy += py * w; wz += pz * w; tw += w

    return (wx / tw, wy / tw, wz / tw) if tw > 0.0 else None


# ──────────────────────────────────────────────────────────────────────────────
# Centroid → joints
# ──────────────────────────────────────────────────────────────────────────────

def centroid_to_joints(target: tuple) -> list:
    tx, ty, tz = target
    # Swap X and Y so the arm pans correctly relative to the box layout
    tx, ty = ty, tx
    bx, by, bz = ARM_BASE
    dx, dy, dz = tx - bx, ty - by, tz - bz
    horiz = math.sqrt(dx**2 + dy**2)

    j1 = clamp(180.0 + math.degrees(math.atan2(dy, -dx)), J1_MIN, J1_MAX)
    j3 = J3_MIN + clamp(horiz / BOX_X, 0.0, 1.0) * (J3_MAX - J3_MIN)
    j2_upper = j3 if j3 > 5.0 else 0.0
    j2 = clamp(math.degrees(math.atan2(dz, max(horiz, 0.01))), J2_MIN, j2_upper)

    return [j1, j2, j3, 0.0, 0.0, 0.0]


# ──────────────────────────────────────────────────────────────────────────────
# Arm controller
# ──────────────────────────────────────────────────────────────────────────────

ERROR_MEANINGS = {
    1: "Emergency stop / software limit",
    2: "Emergency stop from button",
    9: "Position error too large",
    11: "Controller fault — release e-stop and power-cycle",
    16: "Not enabled", 20: "Servo not powered",
}
STATE_MEANINGS = {1: "standby", 2: "moving", 3: "paused", 4: "error", 5: "braked"}


class ArmController:
    def __init__(self):
        log.info("Connecting to arm at %s …", ARM_IP)
        self.arm = XArmAPI(ARM_IP, is_radian=False)
        time.sleep(1.0)

        if self.arm.has_err_warn:
            log.warning("Arm has errors — clearing …")
            self.arm.clean_error()
            self.arm.clean_warn()
            time.sleep(0.5)

        self.arm.motion_enable(enable=True)
        time.sleep(0.5)
        self.arm.set_mode(0)
        self.arm.set_state(0)
        time.sleep(0.5)

        _, state = self.arm.get_state()
        _, err   = self.arm.get_err_warn_code()
        err_val  = err[0] if err else 0
        log.info("Arm state: %s (%s)  |  Error: %s (%s)",
                 state, STATE_MEANINGS.get(state, "?"),
                 err_val, ERROR_MEANINGS.get(err_val, "ok"))

        if err_val != 0:
            raise RuntimeError(
                f"\nArm error {err_val}: {ERROR_MEANINGS.get(err_val, 'unknown')}\n"
                "Fix: release e-stop, then power-cycle the controller box."
            )

        self.readers = {n: SensorReader(n, cfg) for n, cfg in SENSORS.items()}
        self._prev   = RESTING_POSE[:]

    def start(self):
        for r in self.readers.values():
            r.start_reading()

        log.info("Sensors started — waiting 2 s for first frames …")
        time.sleep(2.0)

        log.info("Moving to resting pose …")
        self._send(RESTING_POSE)
        time.sleep(1.0)

        try:
            self._loop()
        except KeyboardInterrupt:
            log.info("Interrupted — returning to rest …")
        finally:
            self._send(RESTING_POSE)
            for r in self.readers.values():
                r.stop()
            self.arm.disconnect()
            log.info("Shutdown complete.")

    def _loop(self):
        interval = 1.0 / LOOP_HZ
        log.info("Control loop running at %d Hz", LOOP_HZ)

        # Single-slot target: always overwrite with the latest command so the
        # arm queue never grows. The motion worker blocks on wait=True then
        # immediately picks up the newest position.
        self._next_joints = None
        self._motion_lock = threading.Lock()
        threading.Thread(target=self._motion_worker, daemon=True).start()

        while True:
            t0 = time.monotonic()

            centroid = compute_centroid(self.readers)
            joints   = centroid_to_joints(centroid) if centroid else RESTING_POSE[:]

            if centroid:
                log.info("Target  X=%.2f\"  Y=%.2f\"  Z=%.2f\"  →  "
                         "J1=%5.1f°  J2=%5.1f°  J3=%5.1f°",
                         centroid[0], centroid[1], centroid[2],
                         joints[0], joints[1], joints[2])

            if self._changed(joints):
                with self._motion_lock:
                    self._next_joints = joints[:]
                self._prev = joints[:]

            time.sleep(max(0.0, interval - (time.monotonic() - t0)))

    def _motion_worker(self):
        """Always executes the most recent joint target, discarding any that
        arrived while the previous move was in progress."""
        while True:
            joints = None
            with self._motion_lock:
                if self._next_joints is not None:
                    joints = self._next_joints
                    self._next_joints = None
            if joints is not None:
                code = self.arm.set_servo_angle(
                    angle=joints,
                    speed=JOINT_SPEED,
                    mvacc=JOINT_ACCEL,
                    wait=True,
                    timeout=2,
                )
                if code not in (0, 1):
                    log.warning("set_servo_angle error %d", code)
            else:
                time.sleep(0.02)

    def _send(self, joints: list):
        """Direct blocking send for resting-pose commands outside the loop."""
        self.arm.set_servo_angle(
            angle=joints, speed=JOINT_SPEED, mvacc=JOINT_ACCEL, wait=True, timeout=5,
        )

    def _changed(self, joints: list) -> bool:
        return any(abs(a - b) > MOVE_THRESHOLD
                   for a, b in zip(joints, self._prev))


if __name__ == "__main__":
    ArmController().start()
