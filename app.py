"""App de Streamlit: medir el pulso con la camara del celular (PPG).

Flujo:
1. La persona sube un video de su dedo cubriendo la camara con el flash.
2. El video se convierte con ffmpeg a H.264 de 640 px (OpenCV no abre el
   HEVC del iPhone).
3. ppg.procesar_video calcula los BPM; video_salida.generar_video crea el
   video procesado.
4. Se muestran los datos del video, los BPM, las metricas, las graficas y el
   video procesado (que se puede descargar).

Correr en la compu:  streamlit run app.py
"""

import os
import re
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import matplotlib.pyplot as plt
import streamlit as st

from ppg import UMBRAL_MOVIMIENTO, procesar_video
from video_salida import generar_video


def convertir(ruta_entrada, ruta_salida):
    """Convierte cualquier video (por ejemplo HEVC del iPhone) a H.264 de 640 px."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg, "-y", "-i", ruta_entrada,
            "-vf", "scale=640:-2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-an",
            ruta_salida,
        ],
        check=True,
        capture_output=True,
    )


def info_video(ruta):
    """Lineas con codec, resolucion y duracion que imprime ffmpeg."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.run([ffmpeg, "-i", ruta], capture_output=True, text=True)
    lineas = p.stderr.splitlines()
    return [l.strip() for l in lineas if "Duration" in l or "Stream" in l]


def datos_original(lineas):
    """Saca formato, resolucion, fps, duracion y si es HDR de las lineas de ffmpeg."""
    datos = {"formato": "?", "resolucion": "?", "fps": "?", "duracion": "?", "hdr": "no"}
    for l in lineas:
        m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", l)
        if m:
            s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            datos["duracion"] = str(round(s, 2)) + " s"
        if "Video:" in l:
            m = re.search(r"Video: (\w+)", l)
            if m:
                datos["formato"] = m.group(1)
            m = re.search(r", (\d{2,5})x(\d{2,5})", l)
            if m:
                datos["resolucion"] = m.group(1) + " x " + m.group(2)
            m = re.search(r"([\d.]+) fps", l)
            if m:
                datos["fps"] = m.group(1)
            if "arib-std-b67" in l or "smpte2084" in l:
                datos["hdr"] = "si (" + ("HLG" if "arib-std-b67" in l else "PQ") + ")"
    return datos


def diagnostico(ruta):
    """Regresa el frame de en medio y el promedio de color (B, G, R)."""
    cap = cv2.VideoCapture(ruta)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None, None
    return frame, frame.reshape(-1, 3).mean(axis=0)


@st.cache_data(show_spinner=False, max_entries=3)
def procesar_subida(datos, extension):
    """Hace todo el trabajo pesado con el video subido.

    Esta guardado en cache: si Streamlit vuelve a correr el script (por
    ejemplo al descargar el video), no se procesa otra vez el mismo archivo.
    Regresa un diccionario; si algo falla trae la llave "error".
    """
    with tempfile.TemporaryDirectory() as carpeta:
        ruta_in = os.path.join(carpeta, "entrada" + extension)
        ruta_conv = os.path.join(carpeta, "video.mp4")
        ruta_proc = os.path.join(carpeta, "procesado.mp4")
        with open(ruta_in, "wb") as f:
            f.write(datos)

        salida = {"lineas": info_video(ruta_in)}
        try:
            convertir(ruta_in, ruta_conv)
        except subprocess.CalledProcessError:
            salida["error"] = "No pude convertir el video. Prueba con otro."
            return salida

        salida["frame"], salida["medias"] = diagnostico(ruta_conv)
        try:
            salida["r"] = procesar_video(ruta_conv)
        except ValueError as e:
            salida["error"] = str(e)
            return salida

        generar_video(ruta_conv, salida["r"], ruta_proc)
        with open(ruta_proc, "rb") as f:
            salida["video"] = f.read()
    return salida


# ======================================================================
# Pagina
# ======================================================================

st.set_page_config(page_title="Pulso con la camara", page_icon="❤️")

st.title("Medir el pulso con la camara del celular")
st.write(
    "Graba un video de 30 segundos a 1 minuto con tu dedo cubriendo la camara trasera "
    "y el flash encendido. Quedate quieto y sin apretar muy fuerte, y sube el video aqui."
)

archivo = st.file_uploader("Sube tu video", type=["mov", "mp4", "m4v"])

if archivo is not None:
    with st.spinner("Procesando el video (puede tardar un minuto)..."):
        s = procesar_subida(archivo.getvalue(), os.path.splitext(archivo.name)[1].lower())

    with st.expander("Detalles del video subido (para depurar)"):
        st.write("Nombre:", archivo.name, "| Tamano (MB):", round(archivo.size / 1e6, 2))
        for linea in s["lineas"]:
            st.code(linea)

    if "frame" in s:
        with st.expander("Lo que ve la app: frame de en medio (para depurar)"):
            if s["frame"] is None:
                st.write("No pude leer ningun frame del video convertido")
            else:
                st.image(s["frame"], channels="BGR")
                st.write("Promedio azul / verde / rojo:", [round(float(m), 1) for m in s["medias"]])

    if "error" in s:
        st.error(s["error"])
        st.stop()

    r = s["r"]

    # ---------- resultado ----------
    col1, col2 = st.columns(2)
    col1.metric("BPM (DFT)", round(r["bpm_fft"], 1))
    col2.metric("BPM (picos)", round(r["bpm_picos"], 1))
    st.caption(
        "Latidos detectados: " + str(r["n_picos"])
        + " | Canal usado: " + r["canal"]
        + " | Calidad por canal: " + str(r["calidades"])
    )

    for aviso in r["avisos"]:
        st.warning(aviso)
    if abs(r["bpm_fft"] - r["bpm_picos"]) > 5:
        st.warning(
            "Los dos metodos no coinciden. Puede que el video tenga movimiento "
            "o poca luz, intenta grabar otra vez."
        )

    # ---------- video procesado ----------
    st.subheader("Video procesado")
    st.video(s["video"])
    st.download_button(
        "Descargar video procesado",
        data=s["video"],
        file_name="pulso_procesado.mp4",
        mime="video/mp4",
        on_click="ignore",
    )

    # ---------- caracteristicas del video ----------
    st.subheader("Caracteristicas del video")
    orig = datos_original(s["lineas"])
    info = r["info"]
    st.table({
        "": ["Formato (codec)", "Resolucion (ancho x alto)", "Cuadros por segundo",
             "Duracion", "Numero de cuadros", "HDR"],
        "Original": [orig["formato"], orig["resolucion"], orig["fps"], orig["duracion"],
                     "-", orig["hdr"]],
        "Analizado (convertido)": [info["formato"], str(info["ancho"]) + " x " + str(info["alto"]),
                                   str(round(info["fps"], 2)), str(round(info["duracion"], 2)) + " s",
                                   str(info["cuadros"]), "no"],
    })
    st.caption("El video se convierte a H.264 de 640 px de ancho antes de analizarlo, "
               "porque OpenCV no abre el formato HEVC del iPhone. La resolucion original es "
               "como la guarda el archivo: el iPhone guarda los videos verticales acostados "
               "y los gira al reproducirlos.")

    # ---------- metricas de desempeno ----------
    st.subheader("Desempeno")
    c1, c2 = st.columns(2)
    c1.metric("Cuadros procesados por segundo", round(r["fps_proceso"], 1))
    c2.metric("Cuadros con movimiento", str(round(r["porc_movimiento"], 1)) + " %")
    st.table({
        "Etapa": list(r["tiempos"].keys()),
        "Tiempo (s)": [round(v, 2) for v in r["tiempos"].values()],
    })

    # ---------- graficas ----------
    st.subheader("Graficas")
    fig1, ax1 = plt.subplots()
    ax1.plot(r["t"], r["senal"])
    ax1.set_xlabel("tiempo (s)")
    ax1.set_ylabel("promedio en la ROI")
    ax1.set_title("Señal cruda (canal " + r["canal"] + ")")
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    ax2.plot(r["tx"], r["y"])
    ax2.plot(r["tx"][r["picos"]], r["y"][r["picos"]], "rv")
    ax2.set_xlabel("tiempo (s)")
    ax2.set_title("Señal filtrada y latidos detectados")
    st.pyplot(fig2)

    fig3, ax3 = plt.subplots()
    ax3.plot(r["f_bpm"], r["espectro"])
    ax3.set_xlabel("BPM")
    ax3.set_ylabel("|X(f)|")
    ax3.set_title("Espectro (DFT)")
    st.pyplot(fig3)

    fig4, ax4 = plt.subplots()
    ax4.plot(r["t"], r["movimiento"])
    ax4.axhline(UMBRAL_MOVIMIENTO, color="r", linestyle="--", label="umbral")
    ax4.set_xlabel("tiempo (s)")
    ax4.set_ylabel("diferencia promedio (niveles de gris)")
    ax4.set_title("Diferencia entre cuadros consecutivos (movimiento)")
    ax4.legend()
    st.pyplot(fig4)

st.caption("Proyecto escolar de procesamiento digital de señales. No es un dispositivo medico.")
