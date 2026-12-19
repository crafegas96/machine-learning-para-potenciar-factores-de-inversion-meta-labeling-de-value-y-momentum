"""Paso 8. Control del sobreajuste (apartados 3.4.3 a 3.4.5 y 4.6).

Reúne todos los intentos de cada factor y calcula el Deflated Sharpe Ratio (DSR) y la
probabilidad de sobreajuste del backtest (PBO). Muestra la tabla 4.6.1.

Uso: python 08_sobreajuste.py (menos de un minuto, después de 05 y 06)
"""

from itertools import combinations

import numpy as np
import pandas as pd

import config as c
import funciones as f

# Regla de posición que pasa al holdout en cada factor (la elige 07_estrategia.py)
CONGELADA = {"Mom": "M1, umbral", "HML": "M1, posición escalada"}


def probabilidades_de_los_intentos(factor):
    """Predicciones de todos los modelos probados, en el orden de la tabla 4.6.1."""
    tabla = f.datos_del_modelo(factor).loc[c.DESCUBRIMIENTO[0]:c.DESCUBRIMIENTO[1]]
    nucleo = c.COMPUESTOS_NUCLEO[factor]
    tabla = f.anadir_interacciones(tabla, nucleo)
    variables = ["ret12"] + nucleo
    interacciones = [f"{v}_x_ret12" for v in nucleo]

    # Versiones anteriores: se descartaron, pero también cuentan como intentos
    intentos = {
        "Modelo ingenuo, sin purga": f.walk_forward(tabla, ["ret12"], "logistica", purga=0),
        "M2 con L2, núcleo": f.walk_forward(tabla, variables, "logistica L2"),
        "M3 con L2, núcleo": f.walk_forward(tabla, variables + interacciones, "logistica L2"),
        "GBM, núcleo": f.walk_forward(tabla, variables, "gbm"),
    }
    # Escalera definitiva: predicciones guardadas por 05_escalera.py
    for nombre, fichero in {"M1, umbral": "M1", "M2, núcleo": "M2",
                            "M2 con L2, diez compuestos": "M2_con_L2",
                            "M3 con L2, diez compuestos": "M3_con_L2",
                            "GBM, diez compuestos": "GBM"}.items():
        intentos[nombre] = f.cargar(f"prediccion_{factor}_{fichero}.csv")
    return intentos


def pbo(netas):
    """Frecuencia con la que el mejor intento en media muestra falla en la otra media.

    `netas` tiene una fila por mes y una columna por intento.
    """
    partes = np.array_split(netas.to_numpy(), c.BLOQUES_PBO)        # 16 bloques de meses seguidos
    n_intentos = netas.shape[1]
    fallos = []
    # Las 12.870 formas de elegir 8 de los 16 bloques
    for elegidos in combinations(range(c.BLOQUES_PBO), c.BLOQUES_PBO // 2):
        dentro = np.concatenate([partes[b] for b in elegidos])
        fuera = np.concatenate([partes[b] for b in range(c.BLOQUES_PBO) if b not in elegidos])
        # Sharpe mensual de cada intento en cada mitad
        sharpe_dentro = dentro.mean(axis=0) / dentro.std(axis=0)
        sharpe_fuera = fuera.mean(axis=0) / fuera.std(axis=0)
        mejor = sharpe_dentro.argmax()
        # Puesto del elegido en la otra mitad: 1 es el peor y n_intentos, el mejor
        puesto = (sharpe_fuera < sharpe_fuera[mejor]).sum() + 1
        fallos.append(puesto <= (n_intentos + 1) / 2)       # queda en la mitad inferior
    return np.mean(fallos)


def mostrar(titulo, netas, estrategia):
    """DSR de la estrategia congelada y PBO del conjunto de intentos."""
    sharpes = netas.mean() / netas.std()                    # mensuales, uno por intento
    n, varianza = len(sharpes), sharpes.var()
    n_ampliado = n + c.PRUEBAS_CRIBADO                      # cuenta también el cribado
    print(f"\n{titulo}: {n} intentos")
    print(f"Sharpe anual máximo por azar: "
          f"{f.sharpe_maximo_por_azar(varianza, n) * np.sqrt(12):.2f}")
    print(f"DSR: {f.dsr(estrategia, varianza, n):.3f} (se exige más de 0,95)")
    print(f"DSR con {n_ampliado} intentos: {f.dsr(estrategia, varianza, n_ampliado):.3f}")
    print(f"PBO: {pbo(netas):.3f} (se exige menos de 0,2)", flush=True)


for factor in ("Mom", "HML"):
    intentos = probabilidades_de_los_intentos(factor)
    # Rentabilidad neta de cada intento, con la regla de umbral
    netas = pd.DataFrame({nombre: f.rentabilidad_neta(p["r"], f.posicion_umbral(p["prob"]))
                          for nombre, p in intentos.items()})
    # El último intento es M1 con la otra regla de posición
    m1 = intentos["M1, umbral"]
    netas["M1, posición escalada"] = f.rentabilidad_neta(m1["r"], f.posicion_escalada(m1["prob"]))
    f.guardar(netas, f"intentos_{factor}.csv")              # los usa 09_holdout.py

    print(f"\n{factor}. Tabla 4.6.1. Sharpe neto anual de cada intento")
    print(netas.apply(f.sharpe).round(2).to_string())
    congelada = netas[CONGELADA[factor]]
    mostrar(factor, netas, congelada)

    # Algunos intentos toman las mismas posiciones todos los meses. Se repite el cálculo sin ellos
    sin_repetidos = netas.loc[:, ~netas.T.duplicated()]
    mostrar(f"{factor}, sin los repetidos", sin_repetidos, congelada)

# El GBM de value reentrenado tras la poda (apartado 4.4.3) se probó después de elegir el modelo.
# Se añade como undécimo intento. `netas` y `congelada` son las de value
podado = f.cargar("prediccion_HML_GBM_podado.csv")
netas["GBM tras la poda"] = f.rentabilidad_neta(podado["r"], f.posicion_umbral(podado["prob"]))
mostrar("HML, con el GBM tras la poda", netas, congelada)
