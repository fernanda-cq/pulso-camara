"""Compara las funciones de dsp_propio.py contra scipy/numpy.

Uso:
    python verificar_dsp.py              (senal sintetica tipo pulso)
    python verificar_dsp.py video.mp4    (ademas, la senal real de un video)

Imprime el error maximo de cada funcion propia contra la de referencia y el
tiempo que tarda cada una. Sirve como tabla para el reporte.
"""

import sys
import time

import numpy as np
from scipy import signal

import dsp_propio as dp


def medir(func, *args):
    """Ejecuta func(*args) y regresa (resultado, tiempo en ms)."""
    t0 = time.perf_counter()
    r = func(*args)
    return r, (time.perf_counter() - t0) * 1000


def senal_sintetica(fs=30.0, duracion=60.0, bpm=72.0, semilla=0):
    """Pulso de bpm latidos por minuto + segunda armonica + deriva lenta + ruido."""
    rng = np.random.default_rng(semilla)
    t = np.arange(int(fs * duracion)) / fs
    f0 = bpm / 60
    x = (np.sin(2 * np.pi * f0 * t) + 0.4 * np.sin(2 * np.pi * 2 * f0 * t + 1)
         + 2 * np.sin(2 * np.pi * 0.05 * t) + 0.3 * rng.standard_normal(len(t)))
    return x + 150


def verificar(nombre, x, fs):
    print("\n==================== " + nombre + " ====================")
    print("muestras:", len(x), "| fs:", round(fs, 2), "Hz")
    x = x - x.mean()
    sos = signal.butter(3, [0.7, 4], btype="band", fs=fs, output="sos")
    filas = []

    # ---- 1) DFT clasica contra np.fft.fft (senal corta, 256 muestras) ----
    corta = x[:256]
    a, t_a = medir(dp.dft, corta)
    b, t_b = medir(np.fft.fft, corta)
    filas.append(("DFT doble ciclo (256 pts)", "np.fft.fft", np.max(np.abs(a - b)), t_a, t_b))

    # ---- 2) filtro causal contra sosfilt ----
    a, t_a = medir(dp.filtrar_sos, sos, x)
    b, t_b = medir(signal.sosfilt, sos, x)
    filas.append(("filtrar_sos", "signal.sosfilt", np.max(np.abs(a - b)), t_a, t_b))

    # ---- 3) filtro ida y vuelta contra sosfiltfilt ----
    y, t_a = medir(dp.filtrar_ida_vuelta, sos, x)
    b, t_b = medir(signal.sosfiltfilt, sos, x)
    filas.append(("filtrar_ida_vuelta", "signal.sosfiltfilt", np.max(np.abs(y - b)), t_a, t_b))

    # ---- 4) espectro en la banda del pulso contra rfft con zero padding ----
    N = 2**16
    f = np.fft.rfftfreq(N, d=1 / fs)
    banda = (f >= 0.7) & (f <= 4)
    a, t_a = medir(dp.dtft, y, fs, f[banda])
    b, t_b = medir(np.fft.rfft, y, N)
    filas.append(("dtft en la banda", "np.fft.rfft (2^16)", np.max(np.abs(np.abs(a) - np.abs(b[banda]))), t_a, t_b))
    bpm_propio = f[banda][np.argmax(np.abs(a))] * 60
    bpm_numpy = f[banda][np.argmax(np.abs(b[banda]))] * 60

    # ---- 5) detector de picos contra find_peaks ----
    dist, prom = int(0.4 * fs), 0.3 * y.std()
    a, t_a = medir(dp.detectar_picos, y, dist, prom)
    (b, _), t_b = medir(lambda: signal.find_peaks(y, distance=dist, prominence=prom))
    iguales = len(a) == len(b) and np.array_equal(a, b)
    filas.append(("detectar_picos", "signal.find_peaks", 0 if iguales else float("nan"), t_a, t_b))

    print("\nfuncion propia             | referencia           | error maximo | propia (ms) | ref (ms)")
    for f_p, f_r, err, ta, tb in filas:
        print(f_p.ljust(26), "|", f_r.ljust(20), "|", ("%.2e" % err).rjust(12), "|",
              ("%.1f" % ta).rjust(11), "|", ("%.2f" % tb).rjust(8))
    print("\nPicos: propio", len(a), "| scipy", len(b), "| mismos indices:", "si" if iguales else "NO")
    print("BPM FFT: propio", round(bpm_propio, 2), "| numpy", round(bpm_numpy, 2))
    rr = np.diff(a) / fs
    print("BPM picos (propio):", round(60 / rr.mean(), 2) if len(rr) else "nan")


if __name__ == "__main__":
    verificar("Senal sintetica (72 BPM)", senal_sintetica(), 30.0)

    for ruta in sys.argv[1:]:
        import cv2
        from ppg import _luma_por_frame
        cap = cv2.VideoCapture(ruta)
        fs = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        luma = _luma_por_frame(ruta)
        verificar(ruta + " (canal luma)", luma[int(3 * fs):], fs)
