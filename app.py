import os
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import matplotlib.pyplot as plt
import streamlit as st

from ppg import procesar_video

st.set_page_config(page_title="Pulso con la camara", page_icon="❤️")

st.title("Medir el pulso con la camara del celular")
st.write(
    "Graba un video de 30 segundos a 1 minuto con tu dedo cubriendo la camara trasera "
    "y el flash encendido. Quedate quieto y sin apretar muy fuerte, y sube el video aqui."
)

archivo = st.file_uploader("Sube tu video", type=["mov", "mp4", "m4v"])


def convertir(ruta_entrada, ruta_salida):
    """Convierte cualquier video (por ejemplo HEVC del iPhone) a H.264 chico."""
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


def info_video(ruta):
    """Lineas con codec, resolucion y duracion que imprime ffmpeg."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.run([ffmpeg, "-i", ruta], capture_output=True, text=True)
    lineas = p.stderr.splitlines()
    return [l.strip() for l in lineas if "Duration" in l or "Stream" in l]


if archivo is not None:
    with tempfile.TemporaryDirectory() as carpeta:
        extension = os.path.splitext(archivo.name)[1]
        ruta_in = os.path.join(carpeta, "entrada" + extension)
        ruta_out = os.path.join(carpeta, "video.mp4")

        with open(ruta_in, "wb") as f:
            f.write(archivo.getbuffer())

        with st.expander("Detalles del video subido (para depurar)"):
            st.write("Nombre:", archivo.name, "| Tamano (MB):", round(archivo.size / 1e6, 2))
            for linea in info_video(ruta_in):
                st.code(linea)

        with st.spinner("Procesando el video..."):
            try:
                convertir(ruta_in, ruta_out)
            except subprocess.CalledProcessError:
                st.error("No pude convertir el video. Prueba con otro.")
                st.stop()

            frame, medias = diagnostico(ruta_out)
            with st.expander("Lo que ve la app: frame de en medio (para depurar)"):
                if frame is None:
                    st.write("No pude leer ningun frame del video convertido")
                else:
                    st.image(frame, channels="BGR")
                    st.write(
                        "Promedio azul / verde / rojo:",
                        [round(float(m), 1) for m in medias],
                    )

            try:
                r = procesar_video(ruta_out)
            except ValueError as e:
                st.error(str(e))
                st.stop()

    col1, col2 = st.columns(2)
    col1.metric("BPM (FFT)", round(r["bpm_fft"], 1))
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

    fig1, ax1 = plt.subplots()
    ax1.plot(r["t"], r["senal"])
    ax1.set_xlabel("tiempo (s)")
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
    ax3.set_title("Espectro")
    st.pyplot(fig3)

st.caption("Proyecto escolar de procesamiento digital de señales. No es un dispositivo medico.")