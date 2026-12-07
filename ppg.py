"""Medicion del pulso (BPM) a partir de un video del dedo sobre la camara (PPG).

Etapas:
1. Lectura del video y separacion en cuadros (OpenCV).
2. Region de interes (ROI) central y promedio de cada canal por cuadro, lo que
   convierte el video en senales 1D (azul, verde, rojo y luma).
3. Deteccion de movimiento por diferencia entre cuadros consecutivos (escala
   de grises, reducidos y suavizados con un filtro Gaussiano). Como el dedo
   tapa toda la camara, la imagen es casi uniforme y lo que mas cambia al
   mover o apretar el dedo es el brillo, asi que esto detecta cambios bruscos
   de un cuadro al siguiente (el pulso solo cambia unas decimas de nivel).
4. Por cada canal: descarte del inicio, resta de la media, filtro pasa banda
   Butterworth (ida y vuelta), espectro y deteccion de picos.
5. Eleccion automatica del canal con el pico espectral mas marcado.

El filtrado, la DFT y la deteccion de picos estan implementados en
dsp_propio.py (verificados contra scipy/numpy en verificar_dsp.py).
"""

import subprocess
import time

import cv2
import imageio_ffmpeg
import numpy as np
from scipy import signal

import dsp_propio as dp

CANALES = ["verde", "rojo", "azul", "luma"]
BANDA = (0.7, 4.0)              # Hz, de 42 a 240 BPM
N_ESPECTRO = 2**16              # resolucion del espectro (como un zero padding a 2^16)
UMBRAL_MOVIMIENTO = 1.5         # niveles de gris promedio entre cuadros seguidos
ANCHO_MOVIMIENTO = 160          # ancho al que se reducen los cuadros para el movimiento


def roi(frame):
    """Region de interes: la mitad central del cuadro en cada eje (25% del area).
    Regresa (x0, y0, x1, y1) en pixeles."""
    h, w = frame.shape[:2]
    return w // 4, h // 4, 3 * w // 4, 3 * h // 4


def _luma_por_frame(ruta, ancho=320, alto=240):
    """Promedio del centro del plano Y (luminancia) de cada frame, leido directo
    del video con ffmpeg, sin pasar por RGB (asi no se recorta cuando la imagen
    es muy roja)."""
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


def _gris_reducido(zona):
    """ROI en escala de grises, reducida a ANCHO_MOVIMIENTO pixeles de ancho y
    suavizada con un Gaussiano 5x5 para que el ruido del sensor no cuente como
    movimiento."""
    alto = max(1, round(ANCHO_MOVIMIENTO * zona.shape[0] / zona.shape[1]))
    chica = cv2.resize(zona, (ANCHO_MOVIMIENTO, alto), interpolation=cv2.INTER_AREA)
    gris = cv2.cvtColor(chica, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(gris, (5, 5), 0)


def leer_video(ruta):
    """Lee el video cuadro por cuadro.

    Regresa (info, senales, movimiento):
    - info: resolucion, fps, cuadros, duracion y formato (codec).
    - senales: promedio de azul, verde y rojo dentro de la ROI por cuadro.
    - movimiento: diferencia absoluta promedio entre cuadros consecutivos
      (el primer cuadro vale 0).
    """
    cap = cv2.VideoCapture(ruta)
    if not cap.isOpened():
        raise ValueError("No pude abrir el video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    codigo = int(cap.get(cv2.CAP_PROP_FOURCC))
    formato = codigo.to_bytes(4, "little").decode("ascii", "replace").strip("\x00 ")

    azul, verde, rojo, movimiento = [], [], [], []
    anterior = None
    ancho = alto = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        alto, ancho = frame.shape[:2]
        x0, y0, x1, y1 = roi(frame)
        zona = frame[y0:y1, x0:x1]
        azul.append(zona[:, :, 0].mean())
        verde.append(zona[:, :, 1].mean())
        rojo.append(zona[:, :, 2].mean())

        gris = _gris_reducido(zona)
        movimiento.append(0.0 if anterior is None else float(np.abs(gris - anterior).mean()))
        anterior = gris
    cap.release()

    n = len(verde)
    info = {
        "ancho": ancho,
        "alto": alto,
        "fps": fps,
        "cuadros": n,
        "duracion": n / fps if fps else 0.0,
        "formato": formato,
    }
    senales = {"azul": np.array(azul), "verde": np.array(verde), "rojo": np.array(rojo)}
    return info, senales, np.array(movimiento)


def filtro_pasabanda(fps, orden=3):
    """Coeficientes (en secciones de segundo orden) del Butterworth pasa banda."""
    return signal.butter(orden, BANDA, btype="band", fs=fps, output="sos")


def analizar_senal(senal, fps, descartar, sos=None, causal=False):
    """Descarta el inicio, filtra y calcula BPM de una senal 1D.

    sos: coeficientes del filtro (por defecto Butterworth orden 3).
    causal: False = filtro ida y vuelta (fase cero, el que usa la app);
            True = filtro normal hacia adelante (solo para comparar).
    Regresa None si la senal no varia (canal plano o saturado).
    """
    inicio = int(descartar * fps)
    x = senal[inicio:]
    tx = np.arange(len(senal))[inicio:] / fps
    x = x - x.mean()

    # filtro pasa banda: coeficientes con scipy, filtrado propio
    if sos is None:
        sos = filtro_pasabanda(fps)
    y = dp.filtrar_sos(sos, x) if causal else dp.filtrar_ida_vuelta(sos, x)
    if y.std() < 1e-6:
        return None

    # BPM con la DFT, evaluada solo en la banda del pulso
    f = np.fft.rfftfreq(N_ESPECTRO, d=1 / fps)
    f = f[(f >= BANDA[0]) & (f <= BANDA[1])]
    Y = np.abs(dp.dtft(y, fps, f))
    bpm_fft = f[np.argmax(Y)] * 60
    calidad = Y.max() / np.median(Y)   # que tan marcado es el pico

    # BPM con picos (intervalos RR)
    avisos = []
    picos = dp.detectar_picos(y, distancia=int(0.4 * fps), prominencia=0.3 * y.std())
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
        "f_bpm": f * 60,
        "espectro": Y,
        "calidad": calidad,
        "avisos": avisos,
    }


def extraer_senales(ruta):
    """Video -> senales 1D. Regresa (info, senales, movimiento, tiempos), donde
    senales tiene "azul", "verde", "rojo" y "luma" del mismo largo."""
    t0 = time.perf_counter()
    info, senales, movimiento = leer_video(ruta)
    t1 = time.perf_counter()
    luma = _luma_por_frame(ruta)
    t2 = time.perf_counter()

    n = min(len(senales["verde"]), len(luma))
    senales = {c: senales[c][:n] for c in ("azul", "verde", "rojo")}
    senales["luma"] = luma[:n]
    tiempos = {"lectura y ROI (OpenCV)": t1 - t0, "luma (ffmpeg)": t2 - t1}
    return info, senales, movimiento[:n], tiempos


def procesar_video(ruta, canal="auto", descartar=3.0):
    """Recibe la ruta de un video de dedo sobre la camara y regresa los BPM.

    canal: "auto" (elige el mejor), "verde", "rojo", "azul" o "luma".
    descartar: segundos del inicio que se ignoran (la camara ajusta exposicion).

    Regresa un diccionario con los BPM, el canal elegido, las senales para
    graficar, los datos del video ("info"), el movimiento por cuadro y los
    tiempos de cada etapa ("tiempos", en segundos, y "fps_proceso").
    """
    if canal != "auto" and canal not in CANALES:
        raise ValueError("canal debe ser 'auto', 'verde', 'rojo', 'azul' o 'luma'")

    t_inicio = time.perf_counter()

    # ---------- 1) video a senales 1D + movimiento ----------
    info, senales, movimiento, tiempos = extraer_senales(ruta)
    t_senales = time.perf_counter()
    fps = info["fps"]
    n = len(movimiento)
    t = np.arange(n) / fps

    if n - int(descartar * fps) < int(8 * fps):
        raise ValueError("El video es muy corto, graba al menos unos 12 segundos")
    if senales["luma"].max() < 5:
        raise ValueError("El video salio casi negro (sin imagen)")

    # ---------- 2) analizar los canales candidatos ----------
    nombres = CANALES if canal == "auto" else [canal]
    resultados = {}
    calidades = {}
    for nombre in nombres:
        a = analizar_senal(senales[nombre], fps, descartar)
        calidades[nombre] = 0.0 if a is None else round(float(a["calidad"]), 1)
        if a is not None:
            resultados[nombre] = a

    if not resultados:
        if canal == "auto":
            raise ValueError("Ningun canal varia lo suficiente (video saturado o dedo mal puesto)")
        raise ValueError("El canal " + canal + " no varia (esta saturado o en 0), prueba con otro")

    elegido = max(resultados, key=lambda k: resultados[k]["calidad"])
    r = resultados[elegido]
    t_fin = time.perf_counter()

    # ---------- 3) movimiento en la parte analizada ----------
    inicio = int(descartar * fps)
    con_movimiento = movimiento[inicio:] > UMBRAL_MOVIMIENTO
    porc_movimiento = 100 * con_movimiento.mean()
    avisos = list(r["avisos"])
    if porc_movimiento > 5:
        avisos.append(
            "Hubo cambios bruscos (movimiento o presion del dedo) en el "
            + str(round(porc_movimiento)) + "% de los cuadros. "
            "Trata de no mover ni apretar el dedo para que la medicion sea mas confiable."
        )

    total = t_fin - t_inicio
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
        "avisos": avisos,
        "info": info,
        "movimiento": movimiento,
        "porc_movimiento": porc_movimiento,
        "tiempos": {**tiempos, "filtro, DFT y picos": t_fin - t_senales, "total": total},
        "fps_proceso": n / total,
    }
