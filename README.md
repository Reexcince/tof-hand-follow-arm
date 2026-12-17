# ToF Hand-Following Robotic Arm

A UFACTORY Lite 6 robotic arm that follows a person's hand in real time. Three 8×8 time-of-flight (ToF) depth sensors, mounted on the walls and ceiling of a box-shaped workspace, each see the hand from a different side. A Raspberry Pi fuses the three depth maps into one 3D hand position, solves inverse kinematics for the arm, and streams joint commands to the arm at 20 Hz.

Built in spring 2026 (code dated May 1–15, 2026; demo video recorded May 15, 2026).

**Demo video:** a 50-second video of the arm following my hand (recorded May 15, 2026) is available on request.


## Hardware

| Part | Role |
|---|---|
| Raspberry Pi | Runs all sensing, fusion, IK and arm control in Python |
| 3 × DFRobot SEN0628 (VL53L7CX 8×8 multizone ToF, onboard RP2040) | Depth maps of the workspace from three sides |
| UFACTORY Lite 6 (6-axis arm) | Follows the hand; controlled over Ethernet with the xArm Python SDK |

### Connections

```mermaid
flowchart LR
    SX["SEN0628 #1<br/>x = 0 wall<br/>(measures X)"] -- USB-C serial<br/>/dev/ttyACM0 --> PI
    SY["SEN0628 #2<br/>y = 0 wall<br/>(measures Y)"] -- USB-C serial<br/>/dev/ttyACM1 --> PI
    SZ["SEN0628 #3<br/>ceiling<br/>(measures Z)"] -- USB-C serial<br/>/dev/ttyACM2 --> PI
    PI["Raspberry Pi<br/>Python 3"] -- Ethernet<br/>xArm SDK --> ARM["UFACTORY Lite 6<br/>controller"]
```

Each SEN0628 streams 8 rows of 8 distances (mm) as ASCII lines over USB at 115200 baud. A value of 4000 means out of range.

### Workspace geometry

The workspace is a 34" × 35" × 32.5" box. Sensor mount centers (inches):

| Sensor | Mounted on | Center | Looks along |
|---|---|---|---|
| X | x = 0 wall | y = 18.5, z = 16.25 | +X |
| Y | y = 0 wall | x = 15.5, z = 18.5 | +Y |
| Z | ceiling, z = 32.5 | x = 17.0, y = 16.25 | −Z (down) |

The arm base sits on the floor at the center of the y = 35" wall, facing into the box.

## How it works

```mermaid
flowchart LR
    A[3 serial reader<br/>threads] --> B[Pixel selection<br/>and weighting]
    B --> C[3-sensor fusion<br/>→ X, Y, Z]
    C --> D[2-link inverse<br/>kinematics → J1-J3]
    D --> E[Moving-average<br/>smoothing + deadband]
    E --> F[xArm SDK<br/>mode 4 joint streaming]
```

1. **Reading the sensors** (`SensorReader`). One thread per sensor reads lines like `y3:312,4000,450,...`, rebuilds complete 8×8 frames and keeps only the newest one behind a lock, so slow processing never backs up the serial buffers.
2. **Finding the hand in each depth map** (`extract`). Only readings between 40 mm (sensor dead zone) and 700 mm (beyond that is background) count. The 6 best pixels are kept and averaged with inverse-distance weights to get a depth and a row/column position. The row/column offset turns into inches using the sensor's 60° field of view (7.5° per zone): `offset = depth × tan(angle)`.
   The Y sensor uses the *nearest* pixels (the hand is closest to it). The X and Z sensors use the *farthest* valid pixels, because the arm itself sits between those sensors and the hand and would otherwise be tracked instead.
3. **Fusing three views** (`fuse`). Each sensor gives its own estimate of all three coordinates: depth along its own axis, plus two lateral offsets from its mount position. The three estimates per axis are combined with a confidence-weighted average, and the result is clamped to the box.
4. **Inverse kinematics** (`solve_ik`). J1 (base pan) comes from `atan2` of the hand's lateral and forward offset from the base. J2 (shoulder) and J3 (elbow) come from a 2-link law-of-cosines solution using the Lite 6 link lengths (shoulder height 243.3 mm, upper arm 200 mm, forearm √(227.6² + 87²) mm, plus 61.5 mm tool offset). Targets out of reach are clamped to the reachable range, and every joint is clamped to safe limits.
5. **Smoothing and motion** (`Smoother`, `RobotController`). Joint angles go through a 3-sample moving average, and moves under 0.5° are skipped to stop jitter. The arm runs in xArm mode 4 (online joint trajectory planning) so each new command replans smoothly from the current motion instead of queueing up. The controller watches the arm state and clears errors and re-enables motion if the arm faults.

## Development path

The `tools/` folder shows how I got the sensors working:

1. **I2C** (`test_sen0628.py`, `test.py`): read raw blocks from the board at address 0x33 with `smbus2`.
2. **UART on the Pi's GPIO pins** (`vl53l7cx_uart.py`, `uart_test.py`, `sensor_diag.py`): switched the DIP switch to UART and implemented DFRobot's binary command protocol (0x55 header, 0xBB end byte).
3. **USB serial** (final): the board's RP2040 streams ready-made ASCII depth frames over USB-C. This needed no GPIO wiring, gave each sensor its own port (`/dev/ttyACM0-2`) and avoided address and pin conflicts with three sensors.
4. **Visualization** (`tof_heatmap.py`, `sensor_debug.py`, `visualize.py`): live heatmaps of each sensor and a live 3D plot of the fused hand position, used to check sensor orientation and calibrate mount positions before connecting the arm.

`src/tof_arm.py` is an earlier controller that used a simpler weighted centroid of all valid pixels and a geometric joint mapping instead of true IK. `src/hand_follow.py` replaced it.

## Running it

```bash
pip install xarm-python-sdk pyserial matplotlib numpy

# Watch the fused 3D hand position (sensors only)
python3 src/visualize.py

# Full pipeline without moving the arm: prints the joint angles it would send
python3 src/hand_follow.py --dry-run

# Drive the arm
python3 src/hand_follow.py --ip <arm IP>
```

## Files

| File | What it is |
|---|---|
| `src/hand_follow.py` | Final controller: sensor readers, fusion, IK, smoothing, arm control, `--dry-run` |
| `src/hand_tracker.py` | Standalone hand tracker (fusion only, no arm) |
| `src/visualize.py` | Live 3D and top/side plots of the fused hand position |
| `src/tof_arm.py` | Earlier controller (centroid + geometric joint mapping) |
| `tools/` | Sensor bring-up and debugging scripts (I2C, UART, heatmaps, diagnostics) |

The DFRobot `DFRobot_matrixLidar.py` driver used by `tools/sensor_diag.py` is DFRobot's unmodified library, available from [DFRobot's GitHub](https://github.com/DFRobot/DFRobot_MatrixLidar).
