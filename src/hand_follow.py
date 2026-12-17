"""
Hand-following Lite 6 controller — three sensor fusion
DFRobot SEN0628 sensors:
  ACM0 → X wall  (facing +X, measures left/right)
  ACM1 → Y wall  (facing +Y, measures front/back)
  ACM2 → Z ceil  (facing -Z, measures up/down)

All sensors: valid range 40–700mm.

Sensor mount positions (inches):
  SX at x=0    wall: centre at (y=18.5,  z=16.25)
  SY at y=0    wall: centre at (x=15.5,  z=18.5)
  SZ at z=32.5 ceil: centre at (x=17.0,  y=16.25)

Robot:
  Base on y=35" wall, centred at x=17", floor level, facing -Y into box.
  Resting joints: [180, 0, 0, 0, 0, 0]

Install:  pip install xarm-python-sdk pyserial --break-system-packages
Run:      python3 hand_follow.py --ip 192.168.1.175
Dry run:  python3 hand_follow.py --ip 192.168.1.175 --dry-run
"""

import argparse
import math
import time
import threading
from collections import deque
from dataclasses import dataclass, field


# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

BOX_X = 34.0
BOX_Y = 35.0
BOX_Z = 32.5

PORTS = {
    "X": "/dev/ttyACM0",
    "Y": "/dev/ttyACM1",
    "Z": "/dev/ttyACM2",
}
BAUD = 115200

# Sensor mount centres (inches)
MOUNT = {
    "X": (18.5,  16.25),   # (y, z) on x=0 wall
    "Y": (15.5,  18.5),    # (x, z) on y=0 wall
    "Z": (17.0,  16.25),   # (x, y) on z=BOX_Z ceiling
}

# SEN0628 constants
GRID        = 8
FOV_DEG     = 60.0
DEG_PER_PIX = FOV_DEG / GRID
CENTER_PIX  = (GRID - 1) / 2.0

MIN_DIST_MM = 40     # sensor deadzone
MAX_DIST_MM = 700    # beyond this = environment, not hand
TOP_N       = 6      # closest pixels to centroid-average

# Filters
TEMPORAL_WINDOW = 5      # rolling average over N frames
MIN_CONF        = 0.25   # minimum confidence per sensor
MAX_JUMP_IN     = 4.0    # max allowed position jump per frame (inches)

# Robot config
BASE_X = BOX_X / 2   # 17.0"
BASE_Y = BOX_Y        # 35.0" — on the far wall
BASE_Z = 0.0

D1 = 243.3
L1 = 200.0
L2 = math.sqrt(227.6**2 + 87.0**2)
D6 =  61.5

J1_MIN, J1_MAX =  90.0, 270.0
J2_MIN         = -90.0
J3_MIN, J3_MAX =   5.0, 180.0

DEFAULT_SPEED = 50
DEFAULT_ACC   = 200
SEND_HZ       = 20
MIN_MOVE_DEG  = 0.5
SMOOTH_WINDOW = 3


# ═════════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class Frame:
    dist: list
    ts: float = field(default_factory=time.monotonic)

    def best(self, n=TOP_N, farthest=False):
        """Return up to n valid pixels sorted by distance.
        farthest=True  → take the deepest pixels (hand past the arm)
        farthest=False → take the closest pixels (hand nearest the sensor)
        """
        valid = [
            (i // GRID, i % GRID, d)
            for i, d in enumerate(self.dist)
            if MIN_DIST_MM <= d <= MAX_DIST_MM
        ]
        valid.sort(key=lambda t: t[2], reverse=farthest)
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
        return (f"X={self.x:5.1f}\"  Y={self.y:5.1f}\"  Z={self.z:5.1f}\"  "
                f"conf={self.conf:.2f}  age={age_ms:.0f}ms")


# ═════════════════════════════════════════════════════════════════════════════
# SENSOR GEOMETRY
# ═════════════════════════════════════════════════════════════════════════════

def mm_to_in(mm):
    return mm / 25.4

def in_to_mm(inches):
    return inches * 25.4

def pix_offset(pix, depth_in):
    angle = (pix - CENTER_PIX) * DEG_PER_PIX
    return depth_in * math.tan(math.radians(angle))


def extract(axis, frame):
    """
    Extract (depth_in, col_off_in, row_off_in, conf) from one sensor frame.

    SY: hand is CLOSEST to sensor → use nearest pixels
    SX, SZ: arm occludes near pixels, hand is DEEPEST → use farthest pixels
    """
    farthest = (axis != "Y")
    best = frame.best(farthest=farthest)
    if not best:
        return None
    total_w = row_w = col_w = dist_w = 0.0
    for row, col, mm in best:
        w = 1.0 / max(mm, 1.0)
        total_w += w
        row_w   += w * row
        col_w   += w * col
        dist_w  += w * mm
    depth   = mm_to_in(dist_w / total_w)
    col_off = pix_offset(col_w / total_w, depth)
    row_off = pix_offset(row_w / total_w, depth)
    conf    = min(1.0, len(best) / TOP_N)
    return depth, col_off, row_off, conf


def fuse(frames):
    """
    Fuse readings from all three sensors into a single HandPos.

    SX (facing +X from x=0 wall):
      depth → X,  col → +Y,  row → -Z

    SY (facing +Y from y=0 wall):
      depth → Y,  col → +X,  row → -Z

    SZ (facing -Z from z=BOX_Z ceiling):
      depth → BOX_Z - Z,  col → +X,  row → +Y
    """
    xs, ys, zs, confs = [], [], [], []

    for axis, frame in frames.items():
        if frame is None:
            continue
        r = extract(axis, frame)
        if r is None:
            continue
        depth, col_off, row_off, conf = r
        if conf < MIN_CONF:
            continue
        m = MOUNT[axis]

        if axis == "X":
            xs.append((depth,            conf))
            ys.append((m[0] + col_off,   conf))
            zs.append((m[1] - row_off,   conf))

        elif axis == "Y":
            xs.append((m[0] + col_off,   conf))
            ys.append((depth,            conf))
            zs.append((m[1] - row_off,   conf))

        elif axis == "Z":
            xs.append((m[0] + col_off,   conf))
            ys.append((m[1] + row_off,   conf))
            zs.append((BOX_Z - depth,    conf))

        confs.append(conf)

    if not confs:
        return None

    def wavg(pairs):
        tw = sum(c for _, c in pairs)
        if tw == 0:
            return sum(v for v, _ in pairs) / len(pairs)
        return sum(v * c for v, c in pairs) / tw

    return HandPos(
        x    = max(0.0, min(BOX_X, wavg(xs) if xs else 0.0)),
        y    = max(0.0, min(BOX_Y, wavg(ys) if ys else 0.0)),
        z    = max(0.0, min(BOX_Z, wavg(zs) if zs else 0.0)),
        conf = sum(confs) / len(confs),
    )


# ═════════════════════════════════════════════════════════════════════════════
# SERIAL READER
# ═════════════════════════════════════════════════════════════════════════════

class SensorReader:
    def __init__(self, axis, port):
        self.axis     = axis
        self.port     = port
        self._latest  = None
        self._lock    = threading.Lock()
        self._running = False
        self._row_buf = []

    def start(self):
        self._running = True
        threading.Thread(target=self._loop, daemon=True,
                         name=f"sen-{self.axis}").start()

    def stop(self):
        self._running = False

    def latest(self):
        with self._lock:
            return self._latest

    def _loop(self):
        import serial
        while self._running:
            try:
                with serial.Serial(self.port, BAUD, timeout=2.0) as ser:
                    print(f"[{self.axis}] Connected on {self.port}")
                    while self._running:
                        line = ser.readline()
                        if line:
                            self._parse(line)
            except Exception as e:
                print(f"[{self.axis}] {e} — retrying in 2s")
                time.sleep(2.0)

    def _parse(self, raw):
        try:
            line = raw.decode("ascii", errors="ignore").strip()
        except Exception:
            return
        if not line or ":" not in line:
            return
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
                    for r in range(GRID) for c in range(GRID)]
            with self._lock:
                self._latest = Frame(dist=flat)
            self._row_buf = []


# ═════════════════════════════════════════════════════════════════════════════
# HAND TRACKER
# ═════════════════════════════════════════════════════════════════════════════

class HandTracker:
    def __init__(self):
        self._readers = {ax: SensorReader(ax, port) for ax, port in PORTS.items()}
        self._pos     = HandPos()
        self._lock    = threading.Lock()
        self._running = False

    def start(self):
        for r in self._readers.values():
            r.start()
        self._running = True
        threading.Thread(target=self._fuse_loop, daemon=True,
                         name="fuse").start()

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
            if pos is not None:
                with self._lock:
                    self._pos = pos
            time.sleep(0.02)


# ═════════════════════════════════════════════════════════════════════════════
# INVERSE KINEMATICS
# ═════════════════════════════════════════════════════════════════════════════

def solve_ik(pos):
    dx = in_to_mm(pos.x - BASE_X)
    dy = in_to_mm(pos.y - BASE_Y)
    dz = in_to_mm(pos.z - BASE_Z)

    forward = -dy    # robot faces -Y, so hand closer to y=0 = more forward
    lateral =  dx    # + = hand to robot's right

    # J1: pan left/right
    j1_offset = math.degrees(math.atan2(lateral, forward))
    j1 = max(J1_MIN, min(J1_MAX, 180.0 + j1_offset))

    # Horizontal reach from base axis (mm)
    reach = math.sqrt(forward**2 + lateral**2)

    # Vertical height of target above shoulder joint
    # D1 = height of shoulder above floor
    # dz = height of hand above floor
    # D6 = tip length (subtract so we target the tip endpoint)
    height = dz - D1

    # 2-link IK: L1=upper arm, L2=forearm reaching to tip (L2+D6)
    effective_L2 = L2 + D6
    dist = math.sqrt(reach**2 + height**2)
    dist = max(abs(L1 - effective_L2) * 1.01, min((L1 + effective_L2) * 0.99, dist))

    cos_j3 = (dist**2 - L1**2 - effective_L2**2) / (2 * L1 * effective_L2)
    cos_j3 = max(-1.0, min(1.0, cos_j3))
    j3 = math.degrees(math.acos(cos_j3))

    alpha    = math.atan2(height, reach)
    cos_beta = (L1**2 + dist**2 - effective_L2**2) / (2 * L1 * dist)
    cos_beta = max(-1.0, min(1.0, cos_beta))
    beta     = math.acos(cos_beta)
    j2       = math.degrees(alpha - beta)

    j3 = max(J3_MIN, min(J3_MAX, j3))
    j2 = max(J2_MIN, min(max(0.0, j3), j2))

    return j1, j2, j3


# ═════════════════════════════════════════════════════════════════════════════
# SMOOTHER
# ═════════════════════════════════════════════════════════════════════════════

class Smoother:
    def __init__(self, n=SMOOTH_WINDOW):
        self._buf = deque(maxlen=n)

    def update(self, angles):
        self._buf.append(angles)
        return tuple(
            sum(a[i] for a in self._buf) / len(self._buf)
            for i in range(len(angles))
        )


# ═════════════════════════════════════════════════════════════════════════════
# ROBOT CONTROLLER
# ═════════════════════════════════════════════════════════════════════════════

class RobotController:
    def __init__(self, ip, speed=DEFAULT_SPEED, acc=DEFAULT_ACC, dry_run=False):
        self.ip      = ip
        self.speed   = speed
        self.acc     = acc
        self.dry_run = dry_run
        self.arm     = None
        self._last   = None
        self._errors = 0

    def connect(self):
        if self.dry_run:
            print("[robot] DRY RUN — not connecting to arm")
            return
        from xarm.wrapper import XArmAPI
        print(f"[robot] Connecting to {self.ip} ...")
        self.arm = XArmAPI(self.ip, is_radian=False)
        time.sleep(0.5)

        # Clear any existing errors aggressively
        self.arm.clean_error()
        self.arm.clean_warn()
        time.sleep(0.3)
        self.arm.motion_enable(enable=True)
        time.sleep(0.3)
        self.arm.set_mode(0)
        self.arm.set_state(0)
        time.sleep(0.5)

        # Check state before switching modes
        code, state = self.arm.get_state()
        print(f"[robot] State after reset: code={code} state={state}")
        if state not in (0, 1, 2):
            print("[robot] Arm not ready — trying second clear...")
            self.arm.clean_error()
            time.sleep(0.3)
            self.arm.motion_enable(enable=True)
            self.arm.set_state(0)
            time.sleep(0.5)

        # Force stop any lingering motion
        self.arm.set_state(4)
        time.sleep(0.3)
        self.arm.set_state(0)
        time.sleep(0.3)

        # Mode 4: joint online trajectory planning
        # Like mode 7 but for joints — new commands interrupt and replan smoothly
        self.arm.set_mode(4)
        self.arm.set_state(0)
        time.sleep(0.5)

        code2, angles = self.arm.get_servo_angle()
        if code2 == 0:
            print(f"[robot] Ready. Joints: {[round(a,1) for a in angles]}")
        code3, state = self.arm.get_state()
        print(f"[robot] Final state: {state}  (0=ready, 3=paused, 4=stopped)")

    def send(self, j1, j2, j3):
        angles = [j1, j2, j3, 0.0, 0.0, 0.0]
        if self._last is not None:
            if max(abs(a-b) for a,b in zip(angles[:3], self._last[:3])) < MIN_MOVE_DEG:
                return
        self._last = angles
        if self.dry_run:
            print(f"\r[DRY] J1={j1:6.1f}°  J2={j2:6.1f}°  J3={j3:6.1f}°",
                  end="", flush=True)
            return

        # Mode 4 handles replanning mid-motion, so state 2 is fine
        _, state = self.arm.get_state()
        if state not in (0, 1, 2):
            print(f"\n[robot] Bad state {state} — resetting...")
            self.arm.clean_error()
            self.arm.motion_enable(enable=True)
            self.arm.set_mode(4)
            self.arm.set_state(0)
            time.sleep(0.3)
            return

        code = self.arm.set_servo_angle(
            angle=angles, speed=self.speed, mvacc=self.acc,
            wait=False, is_radian=False,
        )
        if code not in (0, None):
            self._errors += 1
            print(f"\n[robot] set_servo_angle error {code} (×{self._errors})")
            if self._errors > 5:
                print("[robot] recovering...")
                self.arm.clean_error()
                self.arm.motion_enable(enable=True)
                self.arm.set_mode(4)
                self.arm.set_state(0)
                self._errors = 0
        else:
            self._errors = max(0, self._errors - 1)

    def disconnect(self):
        if self.arm:
            print("\n[robot] Returning to rest...")
            self.arm.set_mode(0)
            self.arm.set_state(0)
            time.sleep(0.3)
            self.arm.set_servo_angle(
                angle=[180, 0, 5, 0, 0, 0],
                speed=30, mvacc=100, wait=True, is_radian=False,
            )
            self.arm.disconnect()
            print("[robot] Disconnected.")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ═════════════════════════════════════════════════════════════════════════════

class HandFollower:
    def __init__(self, ip, speed=DEFAULT_SPEED, acc=DEFAULT_ACC, dry_run=False):
        self.tracker   = HandTracker()
        self.robot     = RobotController(ip, speed, acc, dry_run)
        self.smoother  = Smoother()
        self._interval = 1.0 / SEND_HZ

    def start(self):
        self.tracker.start()
        self.robot.connect()
        print(f"\nTracking at {SEND_HZ} Hz | speed={self.robot.speed} deg/s | Ctrl-C to stop\n")
        try:
            while True:
                t0  = time.monotonic()
                pos = self.tracker.position()

                if pos.conf >= MIN_CONF:
                    result = solve_ik(pos)
                    if result:
                        j1, j2, j3 = self.smoother.update(result)
                        self.robot.send(j1, j2, j3)
                        print(f"\r  {pos}  →  J1={j1:.1f}° J2={j2:.1f}° J3={j3:.1f}°  ",
                              end="", flush=True)
                    else:
                        print(f"\r  {pos}  →  [out of reach]  ", end="", flush=True)
                else:
                    print(f"\r  [no hand — conf={pos.conf:.2f}]  ", end="", flush=True)

                time.sleep(max(0, self._interval - (time.monotonic() - t0)))

        except KeyboardInterrupt:
            print("\n\nStopping...")
        finally:
            self.tracker.stop()
            self.robot.disconnect()


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lite 6 hand-following controller")
    parser.add_argument("--ip",      default="192.168.1.175")
    parser.add_argument("--speed",   type=int, default=DEFAULT_SPEED)
    parser.add_argument("--acc",     type=int, default=DEFAULT_ACC)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    HandFollower(args.ip, args.speed, args.acc, args.dry_run).start()
