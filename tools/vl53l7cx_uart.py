"""
DFRobot SEN0628 — Gravity 8x8 Matrix ToF Sensor
Raspberry Pi UART reader (Python 3)

BEFORE RUNNING:
  1. DIP switch on sensor back set to UART (not I2C)
  2. Power-cycle sensor after changing DIP switch
  3. Wiring:
       Sensor DT  -> Pi Pin 10  (GPIO 15, RXD)
       Sensor CR  -> Pi Pin 8   (GPIO 14, TXD)
       Sensor 3V3 -> Pi Pin 1
       Sensor GND -> Pi Pin 6

Install: pip install pyserial numpy
Run:     python vl53l7cx_uart.py
"""

import serial
import struct
import time
import numpy as np

PORT     = "/dev/serial0"
BAUDRATE = 115200

# ── Protocol constants ────────────────────────────────────────────────────────
FRAME_HEAD       = 0x55
FRAME_END        = 0xBB

CMD_BEGIN        = 0x01
CMD_SET_MODE     = 0x02
CMD_GET_ALL_DATA = 0x03

MODE_8X8         = 0x01
STATUS_OK        = 0x00
# ──────────────────────────────────────────────────────────────────────────────

DEBUG = True   # set True to print raw bytes for every frame


def checksum(data: bytes) -> int:
    cs = 0
    for b in data:
        cs ^= b
    return cs & 0xFF


def build_cmd(cmd_id: int, payload: bytes = b"") -> bytes:
    """HEAD | LEN | CMD | PAYLOAD | XOR_CS | END"""
    length = len(payload) + 1          # cmd + payload
    body   = bytes([cmd_id]) + payload
    cs     = checksum(bytes([length]) + body)
    frame  = bytes([FRAME_HEAD, length]) + body + bytes([cs, FRAME_END])
    if DEBUG:
        print(f"  TX: {frame.hex(' ')}")
    return frame


def read_raw_response(ser: serial.Serial, timeout: float = 2.0) -> bytes:
    """
    Read bytes until we see FRAME_END (0xBB), starting from FRAME_HEAD (0x55).
    Returns the full raw frame including HEAD and END.
    """
    deadline = time.time() + timeout
    buf = b""

    # Sync to HEAD
    while time.time() < deadline:
        b = ser.read(1)
        if not b:
            continue
        if b[0] == FRAME_HEAD:
            buf = b
            break
    else:
        raise TimeoutError("Timeout waiting for frame header 0x55")

    # Read until END byte
    while time.time() < deadline:
        b = ser.read(1)
        if not b:
            continue
        buf += b
        if b[0] == FRAME_END:
            break
    else:
        raise TimeoutError("Timeout waiting for frame end 0xBB")

    if DEBUG:
        print(f"  RX: {buf.hex(' ')}")

    return buf


def parse_response(frame: bytes) -> tuple:
    """
    Parse a raw frame.
    Layout: HEAD(1) LEN(1) RSP_ID(1) PAYLOAD(N) CS(1) END(1)

    The sensor echoes RSP_ID = CMD_ID (not CMD | 0x80 as assumed earlier).
    Returns (rsp_id, status_byte, payload).
    """
    if len(frame) < 5:
        raise ValueError(f"Frame too short: {frame.hex(' ')}")
    if frame[0] != FRAME_HEAD:
        raise ValueError(f"Bad HEAD: 0x{frame[0]:02X}")
    if frame[-1] != FRAME_END:
        raise ValueError(f"Bad END: 0x{frame[-1]:02X}")

    length   = frame[1]             # rsp_id + payload bytes
    body     = frame[2:2 + length]  # rsp_id + payload
    recv_cs  = frame[2 + length]

    exp_cs = checksum(frame[1:2 + length])   # LEN byte + body
    if recv_cs != exp_cs:
        raise ValueError(
            f"CS mismatch: expected 0x{exp_cs:02X} got 0x{recv_cs:02X}"
        )

    rsp_id  = body[0]
    payload = body[1:]
    status  = payload[0] if payload else 0xFF
    return rsp_id, status, payload


def send_cmd(ser: serial.Serial, cmd_id: int,
             payload: bytes = b"", retries: int = 3) -> tuple:
    """
    Send command and return (rsp_id, status, payload).
    Accepts any rsp_id — caller decides if it's valid.
    """
    for attempt in range(1, retries + 1):
        ser.reset_input_buffer()
        ser.write(build_cmd(cmd_id, payload))
        try:
            raw = read_raw_response(ser)
            return parse_response(raw)
        except (TimeoutError, ValueError) as e:
            print(f"  [attempt {attempt}/{retries}] {e}")
            time.sleep(0.15)
    raise RuntimeError(f"CMD 0x{cmd_id:02X} failed after {retries} attempts")


def sensor_begin(ser: serial.Serial) -> None:
    print("  Sending begin()...")
    rsp_id, status, payload = send_cmd(ser, CMD_BEGIN)
    print(f"  begin() -> rsp_id=0x{rsp_id:02X} status=0x{status:02X}")
    # Accept either echo (0x01) or the 0x81 convention
    if rsp_id not in (CMD_BEGIN, CMD_BEGIN | 0x80):
        raise RuntimeError(f"Unexpected RSP ID 0x{rsp_id:02X}")
    if status != STATUS_OK:
        raise RuntimeError(f"begin() status error: 0x{status:02X}")
    print("  begin() OK")


def sensor_set_mode(ser: serial.Serial, mode: int = MODE_8X8) -> None:
    name = "8x8" if mode == MODE_8X8 else "4x4"
    print(f"  Setting mode {name}...")
    rsp_id, status, payload = send_cmd(ser, CMD_SET_MODE, bytes([mode]))
    print(f"  set_mode() -> rsp_id=0x{rsp_id:02X} status=0x{status:02X}")
    if rsp_id not in (CMD_SET_MODE, CMD_SET_MODE | 0x80):
        raise RuntimeError(f"Unexpected RSP ID 0x{rsp_id:02X}")
    if status != STATUS_OK:
        raise RuntimeError(f"set_mode() status error: 0x{status:02X}")
    print(f"  Mode {name} OK")


def request_frame(ser: serial.Serial) -> np.ndarray:
    rsp_id, status, payload = send_cmd(ser, CMD_GET_ALL_DATA)

    if rsp_id not in (CMD_GET_ALL_DATA, CMD_GET_ALL_DATA | 0x80):
        raise ValueError(f"Unexpected RSP ID 0x{rsp_id:02X}")

    # Payload = 64 x uint16 LE (128 bytes), status byte may precede it
    # Try with status byte prefix first (payload[1:]), then without (payload[0:])
    data = payload
    if len(data) > 128 and len(data[1:]) >= 128:
        data = data[1:]   # skip leading status byte if present

    if len(data) < 128:
        raise ValueError(f"Short data payload: {len(data)} bytes")

    distances = struct.unpack_from("<64H", data, 0)
    return np.array(distances, dtype=np.uint16).reshape(8, 8)


def ascii_depth_map(grid: np.ndarray) -> str:
    ramp  = ["██", "▓▓", "▒▒", "░░", "  "]
    valid = grid[grid > 0]
    if valid.size == 0:
        return "  (no valid data)"
    min_d = int(valid.min())
    max_d = int(valid.max())
    span  = max(max_d - min_d, 1)

    lines = []
    for row in range(8):
        cols = []
        for col in range(8):
            d = int(grid[row, col])
            cols.append(" . " if d == 0
                        else ramp[int((d - min_d) / span * (len(ramp) - 1))])
        lines.append(" ".join(cols))
    lines.append(
        f"\n  near={min_d} mm  far={max_d} mm  [██=near  ░░=far  .=no data]"
    )
    return "\n".join(lines)


def print_frame(grid: np.ndarray, n: int) -> None:
    print(f"\n── Frame #{n} ──────────────────────────────")
    print("  Distance (mm)\n")
    for row in range(8):
        print("  " + " ".join(
            f"{int(grid[row, col]):5d}" if grid[row, col] > 0 else "  ---"
            for col in range(8)
        ))
    print()
    print(ascii_depth_map(grid))


def main():
    print(f"Opening {PORT} at {BAUDRATE} baud...")
    ser = serial.Serial(
        port=PORT, baudrate=BAUDRATE,
        bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE, timeout=2.0,
    )
    print("[OK] Port open\n")

    print("Initialising sensor...")
    try:
        sensor_begin(ser)
        sensor_set_mode(ser, MODE_8X8)
    except RuntimeError as e:
        print(f"\n[ERROR] {e}")
        print("\nTry setting DEBUG = True at the top of this script")
        print("to see the raw bytes and diagnose the framing.")
        ser.close()
        return

    print("\nReading frames — Ctrl+C to stop\n")

    frame_count = 0
    error_count = 0
    t_start     = time.time()

    try:
        while True:
            try:
                grid = request_frame(ser)
                frame_count += 1
                print_frame(grid, frame_count)

                valid = grid[grid > 0]
                if valid.size > 0:
                    print(f"  valid={valid.size}/64  "
                          f"min={valid.min()} mm  max={valid.max()} mm  "
                          f"mean={valid.mean():.0f} mm")

                elapsed = time.time() - t_start
                print(f"  fps: {frame_count / max(elapsed, 0.001):.1f}  "
                      f"errors: {error_count}")

            except (TimeoutError, ValueError, RuntimeError) as e:
                error_count += 1
                print(f"[WARN] {e}")
                time.sleep(0.05)

    except KeyboardInterrupt:
        elapsed = time.time() - t_start
        print(f"\n[DONE] {frame_count} frames in {elapsed:.1f}s  "
              f"({frame_count / max(elapsed, 0.001):.1f} fps avg)  "
              f"errors: {error_count}")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
