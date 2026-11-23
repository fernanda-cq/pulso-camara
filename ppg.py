import subprocess

import cv2
import imageio_ffmpeg
import numpy as np
from scipy import signal

CANALES = ["verde", "rojo", "azul", "luma"]


def _luma_por_frame(ruta, ancho=320, alto=240):
    """Promedio del centro del plano Y (luminancia) de cada frame, leido directo
    del video, sin pasar por RGB (asi no se recorta cuando la imagen es muy roja)."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen(
        [ffmpeg, "-i", ruta, "-vf", "scale=" + str(ancho) + ":" + str(alto),
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    medias = []
    tam = ancho * alto
    while True:
        datos = proc.stdout.read(tam)
        if len(datos) < tam:
            break
        frame = np.frombuffer(datos, dtype=np.uint8).reshape(alto, ancho)
        medias.append(frame[alto // 4 : 3 * alto // 4, ancho // 4 : 3 * ancho // 4].mean())
    proc.stdout.close()
    proc.wait()
    return np.array(medias)


def _analizar(senal, fps, descartar):
    """Descarta el inicio, filtra y calcula BPM. Regresa None si la senal no varia."""
    inicio = int(descartar * fps)
    x = senal[inicio:]
    tx = np.arange(len(senal))[inicio:] / fps
    x = x - x.mean()

    sos = signal.butter(3, [0.7, 4], btype="band", fs=fps, output="sos")
    y = signal.sosfiltfilt(sos, x)
    if y.std() < 1e-6:
        return None

    # BPM con FFT
    N = 2**16
    Y = np.abs(np.fft.rfft(y, n=N))
    f = np.fft.rfftfreq(N, d=1 / fps)
    banda = (f >= 0.7) & (f <= 4)
    bpm_fft = f[banda][np.argmax(Y[banda])] * 60
    calidad = Y[banda].max() / np.median(Y[banda])   # que tan marcado es el pico

    # BPM con picos
    avisos = []
    picos, _ = signal.find_peaks(y, distance=int(0.4 * fps), prominence=0.3 * y.std())
    if len(picos) >= 3:
        bpm_picos = 60 / np.diff(tx[picos]).mean()
    else:
        bpm_picos = float("nan")
        avisos.append("No pude detectar suficientes latidos")

    return {
        "bpm_fft": bpm_fft,
        "bpm_picos": bpm_picos,
        "n_picos": len(picos),
        "tx": tx,
        "y": y,
        "picos": picos,
        "f_bpm": f[banda] * 60,
        "espectro": Y[banda],
        "calidad": calidad,
        "avisos": avisos,
    }


def procesar_video(ruta, canal="auto", descartar=3.0):
    """Recibe la ruta de un video de dedo sobre la camara y regresa los BPM.

    canal: "auto" (elige el mejor), "verde", "rojo", "azul" o "luma".
    """
    if canal != "auto" and canal not in CANALES:
        raise ValueError("canal debe ser 'auto', 'verde', 'rojo', 'azul' o 'luma'")

    # ---------- video a senales 1D ----------
    cap = cv2.VideoCapture(ruta)
    if not cap.isOpened():
        raise ValueError("No pude abrir el video")
    fps = cap.get(cv2.CAP_PROP_FPS)

    azul, verde, rojo = [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w, _ = frame.shape
        roi = frame[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        azul.append(roi[:, :, 0].mean())
        verde.append(roi[:, :, 1].mean())
        rojo.append(roi[:, :, 2].mean())
    cap.release()

    luma = _luma_por_frame(ruta)
    n = min(len(verde), len(luma))
    senales = {
        "azul": np.array(azul[:n]),
        "verde": np.array(verde[:n]),
        "rojo": np.array(rojo[:n]),
        "luma": luma[:n],
    }
    t = np.arange(n) / fps

    if n - int(descartar * fps) < int(8 * fps):
        raise ValueError("El video es muy corto, graba al menos unos 12 segundos")
    if senales["luma"].max() < 5:
        raise ValueError("El video salio casi negro (sin imagen)")

    # ---------- analizar los canales candidatos ----------
    nombres = CANALES if canal == "auto" else [canal]
    resultados = {}
    calidades = {}
    for nombre in nombres:
        a = _analizar(senales[nombre], fps, descartar)
        calidades[nombre] = 0.0 if a is None else round(float(a["calidad"]), 1)
        if a is not None:
            resultados[nombre] = a

    if not resultados:
        if canal == "auto":
            raise ValueError("Ningun canal varia lo suficiente (video saturado o dedo mal puesto)")
        raise ValueError("El canal " + canal + " no varia (esta saturado o en 0), prueba con otro")

    elegido = max(resultados, key=lambda k: resultados[k]["calidad"])
    r = resultados[elegido]

    return {
        "bpm_fft": r["bpm_fft"],
        "bpm_picos": r["bpm_picos"],
        "n_picos": r["n_picos"],
        "fps": fps,
        "canal": elegido,
        "calidades": calidades,
        "t": t,
        "senal": senales[elegido],
        "tx": r["tx"],
        "y": r["y"],
        "picos": r["picos"],
        "f_bpm": r["f_bpm"],
        "espectro": r["espectro"],
        "avisos": r["avisos"],
    }