from smbus2 import SMBus
import time

ADDR = 0x33

bus = SMBus(1)

while True:
    try:
        data = bus.read_i2c_block_data(ADDR, 0x01, 32)

        print(data[:16])

        time.sleep(0.1)

    except Exception as e:
        print(e)
