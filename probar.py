# Prueba rapida de procesar_video (correr desde la carpeta pds)
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib.pyplot as plt
from ppg import procesar_video

r = procesar_video("video.mp4")

print("BPM con FFT  :", round(r["bpm_fft"], 1))
print("BPM con picos:", round(r["bpm_picos"], 1))
print("latidos detectados:", r["n_picos"])
print("avisos:", r["avisos"])

plt.plot(r["tx"], r["y"])
plt.plot(r["tx"][r["picos"]], r["y"][r["picos"]], "rv")
plt.xlabel("tiempo (s)")
plt.title("Senal filtrada (canal " + r["canal"] + ") y picos")
plt.show()