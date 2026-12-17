from smbus2 import SMBus
import time

I2C_ADDR = 0x33

bus = SMBus(1)

while True:
    try:
        data = bus.read_i2c_block_data(I2C_ADDR, 0x00, 32)

        print("Raw Data:")
        print(data)
        print()

        time.sleep(0.1)

    except KeyboardInterrupt:
        break

    except Exception as e:
        print("Error:", e)
        time.sleep(1)
