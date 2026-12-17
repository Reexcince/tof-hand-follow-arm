"""
Live hand position visualizer — three sensor fusion
ACM0=X wall, ACM1=Y wall, ACM2=Z ceiling
Run: python3 visualize.py
"""

import math
import time
import threading
from collections import deque
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D  # noqa

# ── Config (must match hand_follow.py) ───────────────────────────────────────
BOX_X = 34.0
BOX_Y = 35.0
BOX_Z = 32.5

PORTS = {
    "X": "/dev/ttyACM0",
    "Y": "/dev/ttyACM1",
    "Z": "/dev/ttyACM2",
}
BAUD = 115200

MOUNT = {
    "X": (18.5,  16.25),
    "Y": (15.5,  18.5),
    "Z": (17.0,  16.25),
}

GRID        = 8
FOV_DEG     = 60.0
DEG_PER_PIX = FOV_DEG / GRID
CENTER_PIX  = (GRID - 1) / 2.0
MIN_DIST_MM = 40
MAX_DIST_MM = 700
TOP_N       = 6

TEMPORAL_WINDOW = 5
MIN_CONF        = 0.25
MAX_JUMP_IN     = 4.0

TRAIL_LEN = 50


# ─────────────────────────────────────────────────────────────────────────────
# Sensor / fusion (mirrors hand_follow.py)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Frame:
    dist: list
    ts: float = field(default_factory=time.monotonic)

    def best(self, n=TOP_N, farthest=False):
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


def mm_to_in(mm):
    return mm / 25.4

def pix_offset(pix, depth_in):
    angle = (pix - CENTER_PIX) * DEG_PER_PIX
    return depth_in * math.tan(math.radians(angle))

def extract(axis, frame):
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


# ─────────────────────────────────────────────────────────────────────────────
# 3D Plot
# ─────────────────────────────────────────────────────────────────────────────

def main():
    tracker = HandTracker()
    tracker.start()

    trail_x = deque(maxlen=TRAIL_LEN)
    trail_y = deque(maxlen=TRAIL_LEN)
    trail_z = deque(maxlen=TRAIL_LEN)

    fig = plt.figure(figsize=(12, 6))

    # 3D view
    ax3 = fig.add_subplot(131, projection='3d')
    ax3.set_xlim(0, BOX_X)
    ax3.set_ylim(0, BOX_Y)
    ax3.set_zlim(0, BOX_Z)
    ax3.set_xlabel('X (in)')
    ax3.set_ylabel('Y (in)')
    ax3.set_zlabel('Z (in)')
    ax3.set_box_aspect([BOX_X, BOX_Y, BOX_Z])
    ax3.set_title('3D view')

    from itertools import product, combinations
    corners = list(product([0, BOX_X], [0, BOX_Y], [0, BOX_Z]))
    for s, e in combinations(corners, 2):
        if sum(abs(a-b) > 0 for a, b in zip(s, e)) == 1:
            ax3.plot(*zip(s, e), 'b-', alpha=0.15, linewidth=0.8)

    # Sensor dots
    sensor_pts = {
        "SX": (0,           MOUNT["X"][0], MOUNT["X"][1], "red"),
        "SY": (MOUNT["Y"][0], 0,           MOUNT["Y"][1], "blue"),
        "SZ": (MOUNT["Z"][0], MOUNT["Z"][1], BOX_Z,       "green"),
    }
    for lbl, (x, y, z, c) in sensor_pts.items():
        ax3.scatter([x], [y], [z], color=c, s=60)
        ax3.text(x, y, z, f' {lbl}', color=c, fontsize=7)

    dot3,   = ax3.plot([], [], [], 'o', color='orange', markersize=10)
    trail3, = ax3.plot([], [], [], '-', color='orange', alpha=0.4, linewidth=1.5)

    # Top-down (X-Y)
    ax_top = fig.add_subplot(132)
    ax_top.set_xlim(0, BOX_X)
    ax_top.set_ylim(0, BOX_Y)
    ax_top.set_xlabel('X (in)')
    ax_top.set_ylabel('Y (in)')
    ax_top.set_title('Top-down (X-Y)')
    ax_top.set_aspect('equal')
    ax_top.grid(True, alpha=0.3)
    ax_top.add_patch(plt.Rectangle((0,0), BOX_X, BOX_Y, fill=False, edgecolor='blue', alpha=0.3))
    dot_top,   = ax_top.plot([], [], 'o', color='orange', markersize=12)
    trail_top, = ax_top.plot([], [], '-', color='orange', alpha=0.4, linewidth=1.5)

    # Side view (X-Z)
    ax_side = fig.add_subplot(133)
    ax_side.set_xlim(0, BOX_X)
    ax_side.set_ylim(0, BOX_Z)
    ax_side.set_xlabel('X (in)')
    ax_side.set_ylabel('Z (in)')
    ax_side.set_title('Side view (X-Z)')
    ax_side.set_aspect('equal')
    ax_side.grid(True, alpha=0.3)
    ax_side.add_patch(plt.Rectangle((0,0), BOX_X, BOX_Z, fill=False, edgecolor='blue', alpha=0.3))
    dot_side,   = ax_side.plot([], [], 'o', color='orange', markersize=12)
    trail_side, = ax_side.plot([], [], '-', color='orange', alpha=0.4, linewidth=1.5)

    info_text = fig.text(0.5, 0.02, '', ha='center', fontsize=11)

    def update(_):
        pos = tracker.position()

        trail_x.append(pos.x)
        trail_y.append(pos.y)
        trail_z.append(pos.z)
        tx, ty, tz = list(trail_x), list(trail_y), list(trail_z)

        dot3.set_data([pos.x], [pos.y])
        dot3.set_3d_properties([pos.z])
        trail3.set_data(tx, ty)
        trail3.set_3d_properties(tz)

        dot_top.set_data([pos.x], [pos.y])
        trail_top.set_data(tx, ty)

        dot_side.set_data([pos.x], [pos.z])
        trail_side.set_data(tx, tz)

        info_text.set_text(
            f"X={pos.x:.1f}\"  Y={pos.y:.1f}\"  Z={pos.z:.1f}\"  conf={pos.conf:.2f}"
        )
        return dot3, trail3, dot_top, trail_top, dot_side, trail_side, info_text

    ani = animation.FuncAnimation(
        fig, update, interval=50, blit=False, cache_frame_data=False
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    try:
        plt.show()
    finally:
        tracker.stop()


if __name__ == "__main__":
    main()
