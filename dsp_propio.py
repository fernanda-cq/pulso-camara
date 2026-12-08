"""DFT, filtro IIR y detector de picos implementados a mano."""

import numpy as np


def dtft(x, fs, freqs, bloque=256):
    """X(f) = suma x[n] e^(-j2pi f n/fs), evaluada solo en las frecuencias dadas."""
    x = np.asarray(x, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    n = np.arange(len(x))
    X = np.zeros(len(freqs), dtype=complex)
    for i in range(0, len(freqs), bloque):
        f = freqs[i:i + bloque]
        W = np.exp(-2j * np.pi * np.outer(f, n) / fs)
        X[i:i + bloque] = W @ x
    return X


def dft(x):
    """DFT con doble ciclo (O(N^2)), para comparar contra np.fft.fft."""
    x = np.asarray(x, dtype=float)
    N = len(x)
    X = np.zeros(N, dtype=complex)
    for k in range(N):
        suma = 0j
        for m in range(N):
            suma += x[m] * np.exp(-2j * np.pi * k * m / N)
        X[k] = suma
    return X


def filtrar_sos(sos, x, zi=None):
    """Filtro IIR en secciones de segundo orden, forma directa II transpuesta."""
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
    """Estados para que el filtro arranque estable con entrada constante 1."""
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
    """Filtrado de fase cero: hacia adelante y luego hacia atras."""
    sos = np.asarray(sos, dtype=float)
    x = np.asarray(x, dtype=float)

    n_coef = 2 * len(sos) + 1
    n_coef -= min(np.sum(sos[:, 2] == 0), np.sum(sos[:, 5] == 0))
    pad = 3 * n_coef
    if len(x) <= pad:
        raise ValueError("La senal es muy corta para filtrar ida y vuelta")

    # extension impar en las orillas para evitar el transitorio
    izq = 2 * x[0] - x[pad:0:-1]
    der = 2 * x[-1] - x[-2:-pad - 2:-1]
    xe = np.concatenate([izq, x, der])

    zi = estados_iniciales(sos)
    y, _ = filtrar_sos(sos, xe, zi * xe[0])
    y = y[::-1]
    y, _ = filtrar_sos(sos, y, zi * y[0])
    y = y[::-1]
    return y[pad:-pad]


def _maximos_locales(x):
    picos = []
    i = 1
    fin = len(x) - 1
    while i < fin:
        if x[i - 1] < x[i]:
            j = i + 1
            while j < fin and x[j] == x[i]:
                j += 1
            if x[j] < x[i]:
                picos.append((i + j - 1) // 2)
            i = j
        else:
            i += 1
    return np.array(picos, dtype=int)


def _filtrar_por_distancia(x, picos, distancia):
    distancia = int(np.ceil(distancia))
    conservar = np.ones(len(picos), dtype=bool)
    orden = np.argsort(x[picos], kind="stable")[::-1]     # del mas alto al mas bajo
    for i in orden:
        if not conservar[i]:
            continue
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
    """Maximos locales, luego distancia minima, luego prominencia minima."""
    x = np.asarray(x, dtype=float)
    picos = _maximos_locales(x)
    if distancia > 1 and len(picos) > 1:
        picos = _filtrar_por_distancia(x, picos, distancia)
    if prominencia > 0 and len(picos) > 0:
        picos = picos[prominencias(x, picos) >= prominencia]
    return picos
