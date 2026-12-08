# Primera version: canal verde y funciones de scipy/numpy
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

cap = cv2.VideoCapture("video.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)

azul, verde, rojo = [], [], []

while True:
    ok, frame = cap.read()
    if not ok:
        break

    h, w, _ = frame.shape
    roi = frame[h//4 : 3*h//4, w//4 : 3*w//4]

    azul.append(roi[:, :, 0].mean())
    verde.append(roi[:, :, 1].mean())
    rojo.append(roi[:, :, 2].mean())

cap.release()

azul = np.array(azul)
verde = np.array(verde)
rojo = np.array(rojo)
t = np.arange(len(verde)) / fps

print("rango azul :", azul.min(), azul.max())
print("rango verde:", verde.min(), verde.max())
print("rango rojo :", rojo.min(), rojo.max())

inicio = int(3 * fps)
x = verde[inicio:]
tx = t[inicio:]

x = x - x.mean()

sos = signal.butter(3, [0.7, 4], btype="band", fs=fps, output="sos")
y = signal.sosfiltfilt(sos, x)

N = 2**16
Y = np.abs(np.fft.rfft(y, n=N))
f = np.fft.rfftfreq(N, d=1/fps)
banda = (f >= 0.7) & (f <= 4)
f_pulso = f[banda][np.argmax(Y[banda])]
bpm_fft = f_pulso * 60

picos, _ = signal.find_peaks(y, distance=int(0.4 * fps), prominence=0.3 * y.std())
rr = np.diff(tx[picos])
bpm_picos = 60 / rr.mean()

print("BPM con FFT  :", round(bpm_fft, 1))
print("BPM con picos:", round(bpm_picos, 1))
print("latidos detectados:", len(picos))

plt.figure()
plt.plot(t, verde)
plt.xlabel("tiempo (s)")
plt.title("Canal verde promedio (crudo)")

plt.figure()
plt.plot(tx, y)
plt.plot(tx[picos], y[picos], "rv")
plt.xlabel("tiempo (s)")
plt.title("Verde filtrado y picos detectados")

plt.figure()
plt.plot(f[banda] * 60, Y[banda])
plt.xlabel("BPM")
plt.title("Espectro")

plt.show()