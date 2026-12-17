#!/usr/bin/env python3
"""
Sensor diagnostic — tests one DFRobot SEN0628 at a time.
Run with the port you want to test:
  python3 sensor_diag.py /dev/ttyACM0
  python3 sensor_diag.py /dev/ttyACM1
  python3 sensor_diag.py /dev/ttyACM2
"""

import serial as _serial
import sys
import time

try:
    from DFRobot_matrixLidar import DFRobot_matrixLidar, DFRobot_matrixLidar_uart
except ImportError:
    print("ERROR: DFRobot_matrixLidar.py not found in current directory.")
    sys.exit(1)


class ToFSensor(DFRobot_matrixLidar_uart):
    def __init__(self, port):
        DFRobot_matrixLidar.__init__(self)
        self.ser = _serial.Serial(port, 115200, timeout=1)
        if not self.ser.isOpen():
            self.ser.open()

    def _recv_data(self, length):
        try:
            return list(self.ser.read(length))
        except Exception:
            return [0] * length


port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0"
print(f"Testing sensor on {port} …")

tof = ToFSensor(port)

print("Calling begin() …")
r = tof.begin()
print(f"  begin() returned: {r}  (0=ok)")

print("Calling set_Ranging_Mode(8) … (takes ~5 s)")
r = tof.set_Ranging_Mode(8)
print(f"  set_Ranging_Mode() returned: {r}  (0=ok)")

if r != 0:
    print("\nMode set FAILED. Possible causes:")
    print("  - Wrong port / sensor not responding")
    print("  - Sensor switched to I2C mode (check the switch on the PCB)")
    sys.exit(1)

print("\nReading 5 frames …\n")
for frame_num in range(5):
    raw = tof.get_all_data()
    print(f"Frame {frame_num+1}: raw bytes returned = {len(raw) if raw else 0}")

    if not raw or len(raw) < 128:
        print("  WARNING: short or empty frame")
        continue

    # Decode as little-endian uint16
    values = []
    for i in range(0, 128, 2):
        v = raw[i] | (raw[i+1] << 8)
        values.append(v)

    valid = [v for v in values if 0 < v <= 700]
    zeros = values.count(0)
    over  = [v for v in values if v > 700]

    print(f"  Valid (1–700 mm): {len(valid)} pixels  "
          f"| Zero: {zeros}  "
          f"| Over 700mm: {len(over)}")

    if valid:
        print(f"  Min={min(valid)}mm  Max={max(valid)}mm  "
              f"Mean={sum(valid)//len(valid)}mm")

    # Print as 8x8 grid
    print("  Grid (mm, 0=invalid):")
    for r in range(8):
        row = values[r*8:(r+1)*8]
        print("   ", "  ".join(f"{v:4d}" for v in row))
    print()
    time.sleep(0.5)
