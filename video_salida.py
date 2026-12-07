"""Genera el video procesado: integra los resultados en una secuencia de video.

Cada cuadro del video original se reduce y se le agrega:
- el recuadro de la region de interes (ROI) que se promedia,
- arriba, los BPM finales (DFT y picos), el canal usado y el tiempo,
- un circulo que "late" cada vez que pasa un latido detectado,
- un aviso cuando hay cambio brusco entre cuadros (movimiento),
- abajo, un panel con la senal filtrada de los ultimos segundos que avanza
  con el video, con los latidos marcados y el BPM "en vivo" (promedio de los
  ultimos intervalos entre latidos).

Los cuadros se dibujan con OpenCV y se mandan a ffmpeg para codificarlos en
H.264 (yuv420p), que se puede reproducir en el iPhone y en el navegador.

Uso desde la terminal:
    python video_salida.py video.mp4            (crea video_procesado.mp4)
    python video_salida.py video.mp4 salida.mp4
"""

import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np

from ppg import UMBRAL_MOVIMIENTO, procesar_video, roi

VENTANA = 6.0        # segundos de senal que se ven en el panel
BLANCO = (255, 255, 255)
NEGRO = (0, 0, 0)
GRIS = (90, 90, 90)
VERDE = (80, 220, 80)
ROJO = (60, 60, 255)
NARANJA = (0, 165, 255)


def _texto(img, texto, pos, escala=0.6, color=BLANCO, grosor=1):
    """Texto sobre un recuadro oscuro semitransparente para que se lea sobre
    cualquier fondo."""
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(texto, fuente, escala, grosor)
    x, y = pos
    xa, ya = max(x - 4, 0), max(y - h - 4, 0)
    xb, yb = min(x + w + 4, img.shape[1]), min(y + base + 2, img.shape[0])
    img[ya:yb, xa:xb] = (img[ya:yb, xa:xb] * 0.35).astype(np.uint8)
    cv2.putText(img, texto, pos, fuente, escala, color, grosor, cv2.LINE_AA)


def _panel_senal(ancho, alto, r, t_actual, escala_y):
    """Dibuja la senal filtrada de los ultimos VENTANA segundos hasta t_actual."""
    panel = np.full((alto, ancho, 3), 25, dtype=np.uint8)
    m = 10                                   # margen en pixeles
    t0 = t_actual - VENTANA
    cv2.line(panel, (m, alto // 2), (ancho - m, alto // 2), GRIS, 1)

    tx, y, picos = r["tx"], r["y"], r["picos"]
    if t_actual < tx[0]:
        _texto(panel, "Ajustando camara (se descartan los primeros", (m, alto // 2 - 12), 0.45)
        _texto(panel, str(round(tx[0])) + " s)", (m, alto // 2 + 14), 0.45)
        return panel, None

    def a_pixel(t, v):
        px = m + (t - t0) / VENTANA * (ancho - 2 * m)
        py = alto / 2 - v / escala_y * (alto / 2 - m)
        return int(round(px)), int(round(np.clip(py, m, alto - m)))

    visible = (tx >= t0) & (tx <= t_actual)
    puntos = np.array([a_pixel(t, v) for t, v in zip(tx[visible], y[visible])], dtype=np.int32)
    if len(puntos) > 1:
        cv2.polylines(panel, [puntos], False, VERDE, 2, cv2.LINE_AA)

    # latidos ya ocurridos
    pasados = picos[tx[picos] <= t_actual]
    for p in pasados[tx[pasados] >= t0]:
        cv2.circle(panel, a_pixel(tx[p], y[p]), 5, ROJO, -1, cv2.LINE_AA)

    # BPM "en vivo": promedio de los ultimos 5 intervalos entre latidos
    bpm_vivo = None
    if len(pasados) >= 3:
        rr = np.diff(tx[pasados[-6:]])
        bpm_vivo = 60 / rr.mean()
        _texto(panel, "ahora: " + str(round(bpm_vivo)) + " BPM", (m, 22), 0.55)
    _texto(panel, "senal filtrada (" + str(int(VENTANA)) + " s)", (ancho - 175, 22), 0.45, GRIS)

    ultimo = tx[pasados[-1]] if len(pasados) else None
    return panel, ultimo


def generar_video(ruta, r, salida, ancho=480):
    """Crea el video procesado en 'salida' a partir del video 'ruta' y del
    resultado r de procesar_video. Regresa la ruta de salida."""
    cap = cv2.VideoCapture(ruta)
    if not cap.isOpened():
        raise ValueError("No pude abrir el video para generar la salida")
    fps = r["fps"]
    ok, frame = cap.read()
    if not ok:
        raise ValueError("El video no tiene cuadros")

    h, w = frame.shape[:2]
    alto_video = int(round(h * ancho / w / 2)) * 2      # par, lo pide H.264
    alto_panel = 160
    alto_total = alto_video + alto_panel
    x0, y0, x1, y1 = [int(round(v * ancho / w)) for v in roi(frame)]
    escala_y = max(np.percentile(np.abs(r["y"]), 99), 1e-9)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", str(ancho) + "x" + str(alto_total), "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast",
         "-movflags", "+faststart", salida],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    texto_bpm = "BPM DFT: " + str(round(r["bpm_fft"], 1)) + "  picos: " + str(round(r["bpm_picos"], 1))
    i = 0
    while ok:
        t = i / fps
        img = cv2.resize(frame, (ancho, alto_video), interpolation=cv2.INTER_AREA)

        # ROI y textos sobre el video
        cv2.rectangle(img, (x0, y0), (x1, y1), BLANCO, 2)
        _texto(img, "ROI", (x0 + 5, y0 + 20), 0.5)
        _texto(img, texto_bpm, (10, 28), 0.65, BLANCO, 2)
        _texto(img, "canal: " + r["canal"] + "   t = " + "%.1f" % t + " s", (10, 54), 0.5)
        if i < len(r["movimiento"]) and r["movimiento"][i] > UMBRAL_MOVIMIENTO:
            _texto(img, "MOVIMIENTO", (10, alto_video - 15), 0.7, NARANJA, 2)

        panel, ultimo = _panel_senal(ancho, alto_panel, r, t, escala_y)

        # corazon que late: crece justo despues de cada latido
        radio = 12
        if ultimo is not None and t - ultimo < 0.15:
            radio = 20
        cv2.circle(img, (ancho - 35, 40), radio, ROJO, -1, cv2.LINE_AA)
        cv2.circle(img, (ancho - 35, 40), radio, BLANCO, 1, cv2.LINE_AA)

        proc.stdin.write(np.vstack([img, panel]).tobytes())
        ok, frame = cap.read()
        i += 1

    cap.release()
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg no pudo crear el video procesado")
    return salida


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python video_salida.py video.mp4 [salida.mp4]")
        sys.exit(1)
    entrada = sys.argv[1]
    salida = sys.argv[2] if len(sys.argv) > 2 else "video_procesado.mp4"
    resultado = procesar_video(entrada)
    print("BPM DFT:", round(resultado["bpm_fft"], 1), "| BPM picos:", round(resultado["bpm_picos"], 1))
    generar_video(entrada, resultado, salida)
    print("Listo:", salida)
