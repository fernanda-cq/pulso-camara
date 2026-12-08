# Pulso con la cámara del celular (PPG)

Proyecto final de Procesamiento Digital de Señales (IME191). Mide la frecuencia cardiaca (BPM) a partir de un video del dedo cubriendo la cámara trasera del celular con el flash encendido (fotopletismografía).

**No es un dispositivo médico.**

## Cómo funciona

1. El video se convierte a H.264 de 640 px y se separa en cuadros (OpenCV).
2. En cada cuadro se toma la región central (ROI) y se promedia cada canal (azul, verde, rojo y luma), lo que da una señal 1D por canal.
3. Se detecta movimiento con la diferencia entre cuadros consecutivos (escala de grises, reducidos y suavizados con un filtro Gaussiano).
4. Cada señal se filtra con un pasa banda Butterworth de orden 3 (0.7 a 4 Hz, de 42 a 240 BPM), aplicado ida y vuelta para no desfasar los picos.
5. El BPM se calcula de dos formas: con el pico de la DFT en la banda del pulso y con el promedio de los intervalos entre latidos detectados.
6. Se elige el canal con el pico espectral más marcado.
7. Se genera un video procesado con la ROI, los BPM y la señal filtrada avanzando en el tiempo.

El filtrado, la DFT y la detección de picos están implementados a mano en `dsp_propio.py` y verificados contra scipy/numpy en `verificar_dsp.py`.

## Archivos

| Archivo | Qué hace |
|---|---|
| `app.py` | App web de Streamlit (la que se usa desde el celular). |
| `ppg.py` | Algoritmo principal: video a señales, movimiento, filtrado, BPM y elección de canal. |
| `dsp_propio.py` | Implementaciones propias: DFT, filtro IIR con ecuación en diferencias (normal e ida y vuelta) y detector de picos. |
| `video_salida.py` | Genera el video procesado. |
| `verificar_dsp.py` | Compara `dsp_propio.py` contra scipy/numpy (error máximo y tiempo). |
| `comparaciones.py` | Compara canales y filtros, filtro causal contra ida y vuelta, y arma la tabla de validación contra conteo manual. |
| `requirements.txt` | Dependencias. |
| `pruebas/` | Scripts de las primeras etapas del desarrollo. |

## Carpetas

| Carpeta | Contenido |
|---|---|
| `videos/` | Videos de prueba: `dedo.mov` (original del iPhone, conteo manual de 72 BPM), `video.mp4` (dedo.mov convertido a H.264) e `IMG_0976.MP4` (1 minuto). |
| `resultados/` | Videos procesados, gráficas de `comparaciones.py` y `validacion.csv`. |
| `figuras_reporte/` | Figuras usadas en el reporte. |
| `reportepds/` | Propuesta del proyecto y reporte técnico en formato IEEE (Word y PDF). |
| `pruebas/` | Scripts de las primeras etapas del desarrollo. |

## Cómo correrlo en la compu

Con el entorno virtual activado (`.\.venv\Scripts\Activate.ps1`) e instaladas las dependencias (`pip install -r requirements.txt`):

```
streamlit run app.py
python video_salida.py videos/video.mp4 resultados/video_procesado.mp4
python verificar_dsp.py videos/video.mp4
cd resultados
python ../comparaciones.py ../videos/dedo.mov:72 ../videos/IMG_0976.MP4
```

En `comparaciones.py`, el número después de `:` es el conteo manual en BPM (latidos contados × 60 / segundos).

## Herramientas

Python con NumPy, SciPy (solo para diseñar los coeficientes del filtro y para verificar), OpenCV y Matplotlib. Streamlit para la interfaz e imageio-ffmpeg para convertir el video.
