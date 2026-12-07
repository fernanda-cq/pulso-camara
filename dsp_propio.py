"""Implementaciones propias de las tecnicas de PDS que usa el proyecto.

Aqui estan escritas "a mano" (con ciclos y formulas) las tres partes que antes
hacia scipy/numpy:

1. DFT (transformada discreta de Fourier) por la definicion.
2. Filtro IIR aplicado con la ecuacion en diferencias, en secciones de segundo
   orden (SOS), y su version de ida y vuelta (fase cero).
3. Detector de picos (maximos locales con distancia minima y prominencia).

scipy y numpy solo se usan en verificar_dsp.py para comprobar que estas
funciones dan el mismo resultado. Lo unico que se sigue pidiendo a scipy es el
DISENO del filtro (los coeficientes del Butterworth con signal.butter); el
filtrado en si se hace aqui.
"""

import numpy as np


# ======================================================================
# 1) DFT
# ======================================================================

def dtft(x, fs, freqs, bloque=256):
    """Evalua la transformada de Fourier de x en las frecuencias que se pidan.

    X(f) = suma_n x[n] * exp(-j 2 pi f n / fs)

    Es la misma formula de la DFT, pero en lugar de usar solo las N
    frecuencias k*fs/N se puede evaluar en cualquier frecuencia. Eso equivale
    a rellenar con ceros (zero padding) y permite calcular solo la banda del
    pulso (0.7 a 4 Hz) con mucha resolucion sin calcular todo el espectro.

    x: senal (N muestras). fs: frecuencia de muestreo en Hz.
    freqs: arreglo de frecuencias en Hz. bloque: cuantas frecuencias se
    calculan a la vez (para no llenar la memoria).
    Regresa un arreglo complejo con X(f) para cada frecuencia.
    """
    x = np.asarray(x, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    n = np.arange(len(x))
    X = np.zeros(len(freqs), dtype=complex)
    for i in range(0, len(freqs), bloque):
        f = freqs[i:i + bloque]
        # matriz de exponenciales: una fila por frecuencia, una columna por muestra
        W = np.exp(-2j * np.pi * np.outer(f, n) / fs)
        X[i:i + bloque] = W @ x
    return X


def dft(x):
    """DFT clasica de N puntos con doble ciclo, X[k] = suma_n x[n] e^(-j2pi kn/N).

    Es O(N^2), asi que solo sirve para senales cortas. Esta para mostrar la
    definicion y compararla contra np.fft.fft.
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    X = np.zeros(N, dtype=complex)
    for k in range(N):
        suma = 0j
        for m in range(N):
            suma += x[m] * np.exp(-2j * np.pi * k * m / N)
        X[k] = suma
    return X


# ======================================================================
# 2) Filtro IIR con ecuacion en diferencias
# ======================================================================

def filtrar_sos(sos, x, zi=None):
    """Aplica un filtro IIR en cascada de secciones de segundo orden.

    Cada fila de sos es [b0, b1, b2, a0, a1, a2] (con a0 = 1) y representa
        y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]
    Se implementa en forma directa II transpuesta, que guarda solo dos
    estados por seccion (z0, z1):
        y[n]  = b0 x[n] + z0
        z0    = b1 x[n] - a1 y[n] + z1
        z1    = b2 x[n] - a2 y[n]
    La salida de una seccion es la entrada de la siguiente.

    zi: estados iniciales (n_secciones x 2). Si es None empiezan en cero.
    Regresa (y, zf) si se dio zi, o solo y si no.
    """
    sos = np.asarray(sos, dtype=float)
    y = np.array(x, dtype=float)
    estados = np.zeros((len(sos), 2)) if zi is None else np.array(zi, dtype=float)

    for s, (b0, b1, b2, a0, a1, a2) in enumerate(sos):
        b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
        z0, z1 = estados[s]
        for n in range(len(y)):
            xn = y[n]
            yn = b0 * xn + z0
            z0 = b1 * xn - a1 * yn + z1
            z1 = b2 * xn - a2 * yn
            y[n] = yn
        estados[s] = z0, z1

    return y if zi is None else (y, estados)


def estados_iniciales(sos):
    """Estados iniciales de cada seccion para que, con entrada constante 1,
    el filtro arranque ya en estado estable (sin transitorio).

    Con x = 1 constante, la salida estable de una seccion es su ganancia en
    DC, g = (b0 + b1 + b2) / (1 + a1 + a2). Despejando de las ecuaciones de
    filtrar_sos con y = g:
        z1 = b2 - a2 g
        z0 = b1 - a1 g + z1
    Como las secciones van en cascada, la entrada de cada una ya viene
    multiplicada por la ganancia de las anteriores.
    """
    sos = np.asarray(sos, dtype=float)
    zi = np.zeros((len(sos), 2))
    escala = 1.0
    for s, (b0, b1, b2, a0, a1, a2) in enumerate(sos):
        b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
        g = (b0 + b1 + b2) / (1 + a1 + a2)
        z1 = b2 - a2 * g
        z0 = b1 - a1 * g + z1
        zi[s] = escala * z0, escala * z1
        escala *= g
    return zi


def filtrar_ida_vuelta(sos, x):
    """Filtrado de fase cero: se filtra hacia adelante y luego hacia atras.

    Al pasar la senal dos veces (una invertida en el tiempo) el retraso de
    fase de la primera pasada se cancela con la segunda, asi los picos no se
    recorren. La magnitud queda al cuadrado (el doble de dB).

    Para que las orillas no tengan transitorio:
    - se extiende la senal en cada extremo con una copia reflejada "impar"
      (2*x[0] - x[k]), de largo 3 * (numero de coeficientes),
    - y el filtro arranca con estados_iniciales escalados al primer valor.
    Es el mismo procedimiento que usa scipy.signal.sosfiltfilt.
    """
    sos = np.asarray(sos, dtype=float)
    x = np.asarray(x, dtype=float)

    n_coef = 2 * len(sos) + 1
    n_coef -= min(np.sum(sos[:, 2] == 0), np.sum(sos[:, 5] == 0))
    pad = 3 * n_coef
    if len(x) <= pad:
        raise ValueError("La senal es muy corta para filtrar ida y vuelta")

    # extension impar en las dos orillas
    izq = 2 * x[0] - x[pad:0:-1]
    der = 2 * x[-1] - x[-2:-pad - 2:-1]
    xe = np.concatenate([izq, x, der])

    zi = estados_iniciales(sos)
    y, _ = filtrar_sos(sos, xe, zi * xe[0])          # ida
    y = y[::-1]
    y, _ = filtrar_sos(sos, y, zi * y[0])            # vuelta
    y = y[::-1]
    return y[pad:-pad]


# ======================================================================
# 3) Detector de picos
# ======================================================================

def _maximos_locales(x):
    """Indices donde x es mayor que sus vecinos. Si el maximo es una meseta
    (varias muestras iguales), regresa la muestra de en medio."""
    picos = []
    i = 1
    fin = len(x) - 1
    while i < fin:
        if x[i - 1] < x[i]:
            j = i + 1
            while j < fin and x[j] == x[i]:     # saltar la meseta
                j += 1
            if x[j] < x[i]:
                picos.append((i + j - 1) // 2)
            i = j
        else:
            i += 1
    return np.array(picos, dtype=int)


def _filtrar_por_distancia(x, picos, distancia):
    """Quita picos que esten a menos de 'distancia' muestras de otro mas alto.
    Se revisan del mas alto al mas bajo."""
    distancia = int(np.ceil(distancia))
    conservar = np.ones(len(picos), dtype=bool)
    orden = np.argsort(x[picos], kind="stable")[::-1]     # del mas alto al mas bajo
    for i in orden:
        if not conservar[i]:
            continue
        # vecinos a la izquierda y derecha demasiado cerca
        k = i - 1
        while k >= 0 and picos[i] - picos[k] < distancia:
            conservar[k] = False
            k -= 1
        k = i + 1
        while k < len(picos) and picos[k] - picos[i] < distancia:
            conservar[k] = False
            k += 1
    return picos[conservar]


def prominencias(x, picos):
    """Prominencia de cada pico: cuanto sobresale respecto al valle mas alto
    que lo separa de un punto mas alto que el (o de la orilla).

    Desde el pico se camina a la izquierda hasta encontrar un valor mayor (o
    la orilla) guardando el minimo; igual a la derecha. La prominencia es
    altura del pico menos el mayor de esos dos minimos.
    """
    prom = np.zeros(len(picos))
    for k, p in enumerate(picos):
        i = p
        min_izq = x[p]
        while i >= 0 and x[i] <= x[p]:
            min_izq = min(min_izq, x[i])
            i -= 1
        i = p
        min_der = x[p]
        while i < len(x) and x[i] <= x[p]:
            min_der = min(min_der, x[i])
            i += 1
        prom[k] = x[p] - max(min_izq, min_der)
    return prom


def detectar_picos(x, distancia=1, prominencia=0.0):
    """Encuentra los latidos en la senal filtrada.

    1. Maximos locales.
    2. Se quitan los que estan a menos de 'distancia' muestras de uno mas alto
       (dos latidos no pueden estar tan cerca).
    3. Se quitan los que tienen prominencia menor a 'prominencia' (picos
       chiquitos causados por ruido).
    Regresa los indices de los picos, igual que scipy.signal.find_peaks con
    los argumentos distance y prominence.
    """
    x = np.asarray(x, dtype=float)
    picos = _maximos_locales(x)
    if distancia > 1 and len(picos) > 1:
        picos = _filtrar_por_distancia(x, picos, distancia)
    if prominencia > 0 and len(picos) > 0:
        picos = picos[prominencias(x, picos) >= prominencia]
    return picos
