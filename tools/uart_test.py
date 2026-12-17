import serial
import time

ser = serial.Serial(
    port='/dev/serial0',
    baudrate=115200,
    timeout=1
)

print("Listening to SEN0628...\n")

while True:
    try:
        if ser.in_waiting:
            data = ser.read(ser.in_waiting)

            print(data.hex(' '))

        time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nStopped")
        break

    except Exception as e:
        print("Error:", e)
        time.sleep(1)
