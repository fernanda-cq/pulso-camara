"""Comparaciones y validacion para el reporte (no lo usa la app).

Por cada video:
1. Compara los canales verde, rojo, azul y luma (Butterworth orden 3).
2. Compara filtros en el mejor canal: Butterworth orden 2, 3 y 4 y
   Chebyshev tipo I orden 3 (rizo de 1 dB).
3. Compara el filtro normal (causal) contra el de ida y vuelta (fase cero),
   midiendo cuanto se recorren los picos.
4. Si se da el conteo manual, calcula el error del sistema.

Al final imprime una tabla de validacion con todos los videos y la guarda en
validacion.csv. Las graficas se guardan como PNG en la carpeta actual.

Los videos se convierten antes igual que en la app (H.264 de 640 px), asi los
resultados son los mismos que daria la app. Todo el analisis usa las
funciones de ppg.py (que a su vez usan dsp_propio.py).

Uso:
    python comparaciones.py dedo.mov IMG_0976.MP4
    python comparaciones.py dedo.mov:72 video2.mov:88      (con conteo manual en BPM)

El conteo manual va en BPM. Si contaste 36 latidos en 30 s: 36 * 60 / 30 = 72.
"""

import csv
import os
import subprocess
import sys
import tempfile
import time

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from ppg import BANDA, CANALES, analizar_senal, extraer_senales, filtro_pasabanda

DESCARTAR = 3.0          # segundos que se descartan al inicio


def preparar(ruta, carpeta):
    """Convierte el video a H.264 de 640 px de ancho, igual que la app."""
    salida = os.path.join(carpeta, "video.mp4")
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", ruta, "-vf", "scale=640:-2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-an", salida],
        check=True, capture_output=True,
    )
    return salida


def filtros(fps):
    """Los filtros pasa banda que se comparan (coeficientes en SOS)."""
    return {
        "Butterworth orden 2": filtro_pasabanda(fps, 2),
        "Butterworth orden 3": filtro_pasabanda(fps, 3),
        "Butterworth orden 4": filtro_pasabanda(fps, 4),
        "Chebyshev I orden 3 (1 dB)": signal.cheby1(3, 1, BANDA, "band", fs=fps, output="sos"),
    }


def desplazamiento_picos(cero, causal, fps):
    """Cuanto se mueven (s) los picos del filtro causal respecto al de fase cero.
    Regresa (mediana, desviacion). Positivo = el filtro causal los pone despues.
    Se ignoran los primeros 5 s porque el filtro causal tiene un transitorio."""
    desde = cero["tx"][0] + 5.0
    pa = cero["tx"][cero["picos"]]
    pb = causal["tx"][causal["picos"]]
    pa = pa[pa > desde]
    pb = pb[pb > desde]
    if len(pa) == 0 or len(pb) == 0:
        return float("nan"), float("nan")
    difs = np.array([pb[np.argmin(np.abs(pb - p))] - p for p in pa])
    return float(np.median(difs)), float(difs.std())


def separar_referencia(texto):
    """'video.mov:72' -> ('video.mov', 72.0). Sin ':numero' regresa (texto, None)."""
    if ":" in texto:
        ruta, resto = texto.rsplit(":", 1)
        try:
            return ruta, float(resto)
        except ValueError:
            pass
    return texto, None


def fmt(v):
    return "nan" if v != v else str(round(float(v), 1))


def comparar(ruta, ref, carpeta):
    """Corre las tres comparaciones de un video, guarda sus graficas y regresa
    una fila para la tabla de validacion."""
    nombre = os.path.splitext(os.path.basename(ruta))[0]
    print("\n==================== " + nombre + " ====================")
    if ref is not None:
        print("Conteo manual de referencia:", ref, "BPM")

    t0 = time.perf_counter()
    info, senales, movimiento, _ = extraer_senales(preparar(ruta, carpeta))
    fps = info["fps"]
    print("fps:", round(fps, 2), "| cuadros:", info["cuadros"],
          "| resolucion analizada:", info["ancho"], "x", info["alto"])

    # ---------- 1) comparar canales (Butterworth orden 3) ----------
    print("\n1) Canales (Butterworth orden 3, ida y vuelta)")
    print("canal   | BPM DFT | BPM picos | latidos | calidad del pico")
    res_canal = {}
    for c in CANALES:
        r = analizar_senal(senales[c], fps, DESCARTAR)
        res_canal[c] = r
        if r is None:
            print(c.ljust(7), "| sin variacion (canal plano, saturado o en 0)")
        else:
            print(c.ljust(7), "|", fmt(r["bpm_fft"]).rjust(7), "|", fmt(r["bpm_picos"]).rjust(9),
                  "|", str(r["n_picos"]).rjust(7), "|", fmt(r["calidad"]))
    validos = {c: r for c, r in res_canal.items() if r is not None}
    if not validos:
        print("Ningun canal varia, se salta este video")
        return None
    mejor = max(validos, key=lambda c: validos[c]["calidad"])
    t_sistema = time.perf_counter() - t0      # lo mismo que hace la app: extraer + 4 canales
    print("Mejor canal:", mejor)

    # ---------- 2) comparar filtros (en el mejor canal) ----------
    print("\n2) Filtros (canal " + mejor + ", ida y vuelta)")
    print("filtro                     | BPM DFT | BPM picos | latidos | calidad")
    res_filtro = {}
    for nombre_f, sos in filtros(fps).items():
        r = analizar_senal(senales[mejor], fps, DESCARTAR, sos)
        res_filtro[nombre_f] = r
        print(nombre_f.ljust(26), "|", fmt(r["bpm_fft"]).rjust(7), "|", fmt(r["bpm_picos"]).rjust(9),
              "|", str(r["n_picos"]).rjust(7), "|", fmt(r["calidad"]))

    # ---------- 3) filtro causal contra ida y vuelta ----------
    print("\n3) Filtro normal (causal) contra ida y vuelta (fase cero), canal " + mejor)
    print("Desplazamiento de los picos con el filtro normal (mediana +- desviacion):")
    for nombre_f, sos in filtros(fps).items():
        z = analizar_senal(senales[mejor], fps, DESCARTAR, sos)
        c = analizar_senal(senales[mejor], fps, DESCARTAR, sos, causal=True)
        med, dev = desplazamiento_picos(z, c, fps)
        print("  " + nombre_f.ljust(26) + ":", round(med, 3), "+-", round(dev, 3), "s")
    cero = res_canal[mejor]
    causal = analizar_senal(senales[mejor], fps, DESCARTAR, causal=True)
    retraso, _ = desplazamiento_picos(cero, causal, fps)

    # ---------- 4) error contra el conteo manual ----------
    r = res_canal[mejor]
    if ref is not None:
        print("\nError contra el conteo manual (" + str(ref) + " BPM), canal " + mejor + ":")
        print("  DFT:", fmt(r["bpm_fft"] - ref), "BPM | picos:", fmt(r["bpm_picos"] - ref), "BPM")

    # ---------- graficas ----------
    t_a, t_b = DESCARTAR, DESCARTAR + 15
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    for i, c in enumerate(CANALES):
        rc = res_canal[c]
        if rc is None:
            ax[i].text(0.5, 0.5, c + ": sin variacion", ha="center", va="center", transform=ax[i].transAxes)
        else:
            m = (rc["tx"] >= t_a) & (rc["tx"] <= t_b)
            ax[i].plot(rc["tx"][m], rc["y"][m])
            ax[i].set_title(c + " (calidad " + fmt(rc["calidad"]) + ", " + fmt(rc["bpm_fft"]) + " BPM)")
    ax[-1].set_xlabel("tiempo (s)")
    fig.suptitle("Comparacion de canales: " + nombre)
    fig.tight_layout()
    fig.savefig("comparacion_canales_" + nombre + ".png", dpi=110)

    fig2, ax2 = plt.subplots(2, 1, figsize=(9, 7))
    for nombre_f, rf in res_filtro.items():
        m = (rf["tx"] >= t_a) & (rf["tx"] <= t_b)
        ax2[0].plot(rf["tx"][m], rf["y"][m] / rf["y"].std(), label=nombre_f)
    ax2[0].set_title("Filtros sobre el canal " + mejor + " (normalizados)")
    ax2[0].set_xlabel("tiempo (s)")
    ax2[0].legend(fontsize=8)
    m = (cero["tx"] >= t_a) & (cero["tx"] <= t_b)
    ax2[1].plot(cero["tx"][m], cero["y"][m] / cero["y"].std(), label="ida y vuelta (fase cero)")
    ax2[1].plot(causal["tx"][m], causal["y"][m] / causal["y"].std(), label="normal (causal)")
    ax2[1].set_title("Desplazamiento de los picos con el filtro normal: " + str(round(retraso, 3)) + " s")
    ax2[1].set_xlabel("tiempo (s)")
    ax2[1].legend(fontsize=8)
    fig2.tight_layout()
    fig2.savefig("comparacion_filtros_" + nombre + ".png", dpi=110)
    plt.close("all")

    inicio = int(DESCARTAR * fps)
    return {
        "video": nombre,
        "duracion_s": round(info["duracion"], 1),
        "canal": mejor,
        "manual_bpm": ref,
        "bpm_dft": round(float(r["bpm_fft"]), 2),
        "bpm_picos": round(float(r["bpm_picos"]), 2),
        "latidos": r["n_picos"],
        "movimiento_pct": round(100 * float(np.mean(movimiento[inicio:] > 1.5)), 1),
        "tiempo_s": round(t_sistema, 2),
        "cuadros_por_s": round(info["cuadros"] / t_sistema, 1),
    }


def tabla_validacion(filas):
    """Imprime la tabla final y la guarda en validacion.csv."""
    print("\n==================== VALIDACION ====================")
    enc = ["video", "manual", "DFT", "err DFT", "err% DFT", "picos", "err picos", "err% picos",
           "canal", "cuadros/s"]
    print(" | ".join(enc))
    errores_dft, errores_picos = [], []
    for f in filas:
        ref = f["manual_bpm"]
        if ref is not None:
            e1 = f["bpm_dft"] - ref
            e2 = f["bpm_picos"] - ref
            f["error_dft"], f["error_picos"] = round(e1, 2), round(e2, 2)
            f["error_rel_dft_pct"] = round(100 * abs(e1) / ref, 2)
            f["error_rel_picos_pct"] = round(100 * abs(e2) / ref, 2)
            errores_dft.append(e1)
            errores_picos.append(e2)
        g = lambda k: "-" if f.get(k) is None else str(f[k])
        print(" | ".join([f["video"], g("manual_bpm"), g("bpm_dft"), g("error_dft"), g("error_rel_dft_pct"),
                          g("bpm_picos"), g("error_picos"), g("error_rel_picos_pct"), f["canal"],
                          g("cuadros_por_s")]))

    if errores_dft:
        for nombre, e in (("DFT", np.array(errores_dft)), ("picos", np.array(errores_picos))):
            print("Resumen " + nombre + ": error absoluto medio (MAE) =", round(float(np.mean(np.abs(e))), 2),
                  "BPM | RMSE =", round(float(np.sqrt(np.mean(e**2))), 2),
                  "BPM | error maximo =", round(float(np.max(np.abs(e))), 2), "BPM")
    else:
        print("(sin conteos manuales: agrega ':BPM' despues del nombre del video)")

    campos = ["video", "duracion_s", "canal", "manual_bpm", "bpm_dft", "error_dft", "error_rel_dft_pct",
              "bpm_picos", "error_picos", "error_rel_picos_pct", "latidos", "movimiento_pct",
              "tiempo_s", "cuadros_por_s"]
    with open("validacion.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)
    print("Tabla guardada en validacion.csv")


if __name__ == "__main__":
    entradas = sys.argv[1:] or ["video.mp4"]
    filas = []
    with tempfile.TemporaryDirectory() as carpeta:
        for e in entradas:
            ruta, ref = separar_referencia(e)
            fila = comparar(ruta, ref, carpeta)
            if fila is not None:
                filas.append(fila)
    tabla_validacion(filas)
