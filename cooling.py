"""Short rests for the graphics card. A hot card lowers its clock so far that each step costs about twice the energy;
working at full clock and resting in between is faster in the same heat, and kinder to the computer."""
import ctypes
import time

HOT, COOL = 86, 82  # degrees Celsius: rest from here, go on from there. The chip itself cools by 4 degrees in 2 seconds
LONGEST = 4         # seconds; a rest never takes longer, so the training also goes on in a warm computer


class Card:
    def __init__(self, number=0):
        self.lib, self.handle, self.rested = None, ctypes.c_void_p(), 0.0
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() == 0 and lib.nvmlDeviceGetHandleByIndex_v2(number, ctypes.byref(self.handle)) == 0:
                self.lib = lib
        except (OSError, AttributeError):
            pass

    def temperature(self):
        """Degrees, or None if the card does not tell."""
        t = ctypes.c_uint()
        return t.value if self.lib and self.lib.nvmlDeviceGetTemperature(self.handle, 0, ctypes.byref(t)) == 0 else None

    def rest_if_hot(self, hot=HOT, cool=COOL):
        t0, t = time.time(), self.temperature()
        if t is None or t < hot:
            return
        while t is not None and t > cool and time.time() - t0 < LONGEST:
            time.sleep(0.25)
            t = self.temperature()
        self.rested += time.time() - t0
