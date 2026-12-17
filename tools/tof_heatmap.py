import serial
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import re

# ── CONFIG ─────────────────────────────────────────────
PORT  = "/dev/ttyACM0"
BAUD  = 115200
GRID  = 8
# ───────────────────────────────────────────────────────

ser = serial.Serial(PORT, BAUD, timeout=0.01)
buffer = []

fig, ax = plt.subplots(figsize=(6, 6))
fig.patch.set_facecolor('#111')
ax.set_facecolor('#111')
ax.set_xticks([])
ax.set_yticks([])
ax.set_title('VL53L7CX — Live Depth Map', color='white', fontsize=13, pad=10)

grid = np.zeros((GRID, GRID))
im = ax.imshow(grid, cmap='plasma', vmin=0, vmax=3500,
               interpolation='bilinear', aspect='equal')

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label('Distance (mm)', color='white', fontsize=10)
cbar.ax.yaxis.set_tick_params(color='white')
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
plt.tight_layout()

def update(frame):
    global buffer
    try:
        raw = ser.read(ser.in_waiting or 1).decode('utf-8', errors='ignore')
        nums = [int(n) for n in re.findall(r'\d+', raw) if int(n) < 99999]
        buffer.extend(nums)
        if len(buffer) >= 64:
            im.set_data(np.array(buffer[:64], dtype=float).reshape(GRID, GRID))
            buffer = buffer[64:]
    except:
        pass
    return [im]

ani = animation.FuncAnimation(fig, update, interval=1, blit=True, cache_frame_data=False)
plt.show()
ser.close()
