"""Paso 7. Estrategia filtrada frente a las referencias (apartados 3.3.8, 3.4.1, 3.4.2 y 4.5).

Convierte las probabilidades del modelo ingenuo (M1) en posiciones, resta los costes y las
compara con el factor sin filtrar y con el factor escalado por volatilidad.

Muestra las tablas 4.5.1, 4.5.2 y 4.5.3.

Uso: python 07_estrategia.py (unos segundos, después de 05_escalera.py)
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as c
import funciones as f

# Escalones con variables de régimen que cumplen los tres primeros criterios (tabla 4.3.2)
ESCALONES_CRITERIO_4 = {"Mom": "M2", "HML": "GBM"}

nucleo = f.cargar("nucleo.csv")

for factor in ("Mom", "HML"):
    m1 = f.cargar(f"prediccion_{factor}_M1.csv")        # 300 meses fuera de muestra
    r = m1["r"]

    # 1. Regla que pasa al holdout. Depende de la calibración y no de la rentabilidad: solo se
    #    usa la probabilidad para decidir el tamaño si las probabilidades son fiables
    tabla = f.datos_del_modelo(factor).loc[c.DESCUBRIMIENTO[0]:c.DESCUBRIMIENTO[1]]
    base = f.walk_forward(tabla, [], "tasa base")
    calibrado = f.perdida(m1) < min(np.log(2), f.perdida(base))
    congelada = "M1, posición escalada" if calibrado else "M1, umbral"
    print(f"\n{factor}. Log-loss de M1: {f.perdida(m1):.3f}. Tasa base: {f.perdida(base):.3f}. "
          f"Regla congelada: {congelada}")

    # 2. Posición de cada mes en cada estrategia
    posiciones = {
        "Sin filtrar": pd.Series(1.0, index=r.index),
        "Escalado por volatilidad": f.posicion_volatilidad(r, nucleo[f"{factor}_vol"]),
        "M1, umbral": f.posicion_umbral(m1["prob"]),
        "M1, posición escalada": f.posicion_escalada(m1["prob"]),
    }

    # 3. Rentabilidad neta y métricas
    netas = pd.DataFrame({e: f.rentabilidad_neta(r, p) for e, p in posiciones.items()})
    metricas = {e: f.metricas(netas[e], posiciones[e]) for e in netas}
    print(f"\n{factor}. Tabla 4.5.1 (Mom) o 4.5.2 (HML)")
    print(pd.DataFrame(metricas).round(2).to_string())

    # 4. Meses en los que el filtro sale del factor: de ahí viene la mejora de la regla de umbral
    print(f"\n{factor}. Rentabilidad del factor en los meses fuera (%)")
    print(r[posiciones["M1, umbral"] == 0].to_string())

    # 5. Comparación con las referencias
    spearman = spearmanr(m1["prob"], r)
    filas = {}
    for regla in ("M1, umbral", "M1, posición escalada"):
        dif_factor, p_factor = f.ledoit_wolf(netas[regla], netas["Sin filtrar"])
        dif_vol, p_vol = f.ledoit_wolf(netas[regla], netas["Escalado por volatilidad"])
        filas[regla] = {
            "Spearman": spearman.statistic, "p Spearman": spearman.pvalue,
            "dif. con el factor": dif_factor, "p factor": p_factor,
            "dif. con el escalado": dif_vol, "p escalado": p_vol,
            # Criterio 4: superar al factor escalado por volatilidad de forma significativa
            "criterio 4": dif_vol > 0 and p_vol < 0.05,
        }
    print(f"\n{factor}. Tabla 4.5.3. Spearman y test de Ledoit y Wolf")
    print(pd.DataFrame(filas).T.to_string(float_format="{:.3f}".format))

    # 6. Criterio 4 de un modelo con régimen: superar también a M1, con la regla de umbral
    escalon = ESCALONES_CRITERIO_4[factor]
    prob = f.cargar(f"prediccion_{factor}_{escalon}.csv")["prob"]
    neta = f.rentabilidad_neta(r, f.posicion_umbral(prob))
    print(f"\n{factor}. Criterio 4 de {escalon}. Sharpe neto: {f.sharpe(neta):.2f}")
    for referencia in ("M1, umbral", "Escalado por volatilidad"):
        diferencia, p = f.ledoit_wolf(neta, netas[referencia])
        print(f"Diferencia con {referencia}: {diferencia:.2f} (p = {p:.3f})")
