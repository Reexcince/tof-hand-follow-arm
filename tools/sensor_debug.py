import serial
import numpy as np
import threading
import re
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ── CONFIG ─────────────────────────────────────────────
SENSORS = {
    'X': '/dev/ttyACM0',
    'Y': '/dev/ttyACM2',
    'Z': '/dev/ttyACM1',
}
BAUD      = 115200
GRID      = 8
MAX_RANGE = 900  # mm
# ───────────────────────────────────────────────────────

grids = {
    'X': np.zeros((GRID, GRID)),
    'Y': np.zeros((GRID, GRID)),
    'Z': np.zeros((GRID, GRID)),
}
lock = threading.Lock()

def read_sensor(axis, port):
    buf = []
    try:
        ser = serial.Serial(port, BAUD, timeout=0.01)
        while True:
            try:
                raw  = ser.read(ser.in_waiting or 1).decode('utf-8', errors='ignore')
                nums = [int(n) for n in re.findall(r'\d+', raw) if int(n) < 99999]
                buf.extend(nums)
                if len(buf) >= 64:
                    grid = np.array(buf[:64], dtype=float).reshape(GRID, GRID)
                    buf  = buf[64:]
                    with lock:
                        grids[axis] = grid
            except Exception:
                pass
    except Exception as e:
        print(f"[{axis}] Serial error: {e}")

for axis, port in SENSORS.items():
    t = threading.Thread(target=read_sensor, args=(axis, port), daemon=True)
    t.start()
    print(f"[{axis}] Started on {port}")

# ── PLOT ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 6), facecolor='#111')
fig.patch.set_facecolor('#111')
fig.suptitle('Live 8×8 Sensor Data', color='white', fontsize=14, y=1.01)

ims   = {}
texts = {}
axis_labels = ['X', 'Y', 'Z']
colors = ['#e74c3c', '#2ecc71', '#3498db']

for i, (axis, color) in enumerate(zip(axis_labels, colors)):
    ax = axes[i]
    ax.set_facecolor('#111')
    ax.set_title(f'Sensor {axis}', color=color, fontsize=13, fontweight='bold', pad=10)
    ax.set_xticks(range(GRID))
    ax.set_yticks(range(GRID))
    ax.set_xticklabels(range(GRID), color='#888', fontsize=7)
    ax.set_yticklabels(range(GRID), color='#888', fontsize=7)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(1.5)

    im = ax.imshow(grids[axis], cmap='plasma', vmin=0, vmax=MAX_RANGE,
                   interpolation='nearest', aspect='equal')
    ims[axis] = im

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('mm', color='#888', fontsize=8)
    cbar.ax.yaxis.set_tick_params(color='#888', labelsize=7)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#888')

    # Text labels for each cell
    texts[axis] = []
    for row in range(GRID):
        row_texts = []
        for col in range(GRID):
            t = ax.text(col, row, '0', ha='center', va='center',
                        fontsize=6.5, color='white', fontweight='bold')
            row_texts.append(t)
        texts[axis].append(row_texts)

plt.tight_layout()

def animate(frame):
    with lock:
        data = {ax: grids[ax].copy() for ax in axis_labels}

    for axis in axis_labels:
        ims[axis].set_data(data[axis])
        for row in range(GRID):
            for col in range(GRID):
                val = int(data[axis][row, col])
                texts[axis][row][col].set_text(str(val))
                texts[axis][row][col].set_color('white' if val < MAX_RANGE * 0.6 else '#111')

    return list(ims.values())

ani = animation.FuncAnimation(fig, animate, interval=50, blit=False, cache_frame_data=False)
plt.show()
