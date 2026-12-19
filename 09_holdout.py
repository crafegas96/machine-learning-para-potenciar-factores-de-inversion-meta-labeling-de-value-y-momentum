"""Paso 9. Evaluación final en el holdout, 2000-2026 (apartados 3.3.9 y 4.7).

El holdout se evaluó una sola vez durante el trabajo, con el procedimiento del apartado 3.3.9
decidido de antemano. Este script reproduce ese resultado: aquí no se elige nada. El modelo
(M1), sus variables y la regla de posición vienen del descubrimiento.

Muestra las tablas 4.7.1 a 4.7.5.

Uso: python 09_holdout.py (unos minutos, después de 05 y 08)
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as c
import funciones as f

PRIMER_ANO = 2000
# Regla de posición congelada en cada factor (la elige 07_estrategia.py)
REGLAS = {"Mom": f.posicion_umbral, "HML": f.posicion_escalada}


def aciertos(prediccion):
    """Meses en los que acierta la decisión de estar dentro o fuera del factor."""
    dentro = prediccion["prob"] > 0.5
    sube = prediccion["r"] > 0
    return {
        "Acierto: dentro y sube": (dentro & sube).sum(),
        "Acierto: fuera y no sube": (~dentro & ~sube).sum(),
        "Error: dentro y no sube": (dentro & ~sube).sum(),
        "Error: fuera y sube": (~dentro & sube).sum(),
        "Total de aciertos": (dentro == sube).sum(),
        "Aciertos sin salir nunca": sube.sum(),     # la referencia: quedarse siempre dentro
        "Meses": len(prediccion),
    }


# ---------------------------------------------------------------------------
# 1. Los factores en los dos periodos
# ---------------------------------------------------------------------------

factores = f.cargar("factores.csv")[["Mom", "HML"]]
nucleo = f.cargar("nucleo.csv")
for inicio, fin in (c.DESCUBRIMIENTO, c.HOLDOUT):
    print(f"\nTabla 4.7.1. Factores de {inicio} a {fin}")
    print(f.estadisticos(factores.loc[inicio:fin]).round(2).T.to_string())

# ---------------------------------------------------------------------------
# 2. Predicciones y estrategia de cada factor
# ---------------------------------------------------------------------------

tabla_aciertos = {}
for factor in ("Mom", "HML"):
    # Se entrena desde 1970 y se predice hasta septiembre de 2026
    tabla = f.datos_del_modelo(factor).loc[c.DESCUBRIMIENTO[0]:c.HOLDOUT[1]]

    # Resultado principal: M1 se reentrena cada cinco años con todos los meses anteriores
    m1 = f.walk_forward(tabla, ["ret12"], "logistica", PRIMER_ANO)
    base = f.walk_forward(tabla, [], "tasa base", PRIMER_ANO)
    r = m1["r"]

    # Puerta de calidad y calibración, con los mismos criterios que en el descubrimiento
    sombras = f.auc_de_las_sombras(tabla, "logistica", ["ret12"], ["ret12"], PRIMER_ANO)
    umbral = np.quantile(sombras, 0.95)
    calibrado = f.perdida(m1) < min(np.log(2), f.perdida(base))
    print(f"\n{factor}. Capacidad de predicción en {len(m1)} meses")
    print(f"AUC: {f.auc(m1):.3f}. Percentil 95 de las sombras: {umbral:.3f}. "
          f"Supera la puerta: {f.auc(m1) > umbral}")
    print(f"Log-loss: {f.perdida(m1):.3f}. Tasa base: {f.perdida(base):.3f}. "
          f"Calibrado: {calibrado}")
    print(f"Probabilidad media: {m1['prob'].mean():.2f}. Meses positivos: {m1['y'].mean():.1%}")

    por_bloque = pd.DataFrame({
        "AUC": f.auc_por_bloque(m1),
        "meses fuera": (m1["prob"] <= 0.5).groupby(m1["bloque"]).sum(),
        # Favorable: AUC mayor que 0,5 y log-loss menor que el de la tasa base
        "favorable": {b: f.auc(p) > 0.5 and f.perdida(p) < f.perdida(base[base["bloque"] == b])
                      for b, p in m1.groupby("bloque")},
    })
    print(f"\n{factor}. Tabla 4.7.2. Resultados por bloque")
    print(por_bloque.round(3).to_string())

    # Análisis secundario: un solo modelo, entrenado antes del 2000, predice todo el holdout
    anterior = tabla[tabla.index < pd.Period(c.HOLDOUT[0]) - c.PURGA]
    unico = m1.copy()
    modelo = f.entrenar(anterior, ["ret12"], "logistica")
    unico["prob"] = modelo.predict_proba(tabla.loc[c.HOLDOUT[0]:, ["ret12"]])[:, 1]
    print(f"\n{factor}. AUC con un entrenamiento único: {f.auc(unico):.3f}")

    # Estrategia con la regla congelada y las dos referencias
    posiciones = {
        "Sin filtrar": pd.Series(1.0, index=r.index),
        "Escalado por volatilidad": f.posicion_volatilidad(r, nucleo[f"{factor}_vol"]),
        "M1": REGLAS[factor](m1["prob"]),
    }
    netas = pd.DataFrame({e: f.rentabilidad_neta(r, p) for e, p in posiciones.items()})
    metricas = {e: f.metricas(netas[e], posiciones[e]) for e in netas}
    print(f"\n{factor}. Tabla 4.7.3. Estrategias")
    print(pd.DataFrame(metricas).round(2).to_string())

    # Comparación con las referencias y DSR. El número de intentos y la dispersión de sus Sharpe
    # son los del descubrimiento, porque fue allí donde se eligió la estrategia
    dif_factor, p_factor = f.ledoit_wolf(netas["M1"], netas["Sin filtrar"])
    dif_vol, p_vol = f.ledoit_wolf(netas["M1"], netas["Escalado por volatilidad"])
    spearman = spearmanr(m1["prob"], r)
    intentos = f.cargar(f"intentos_{factor}.csv")
    sharpes = intentos.mean() / intentos.std()
    print(f"\n{factor}. Criterios (con la tabla 4.7.3, completan la columna 2000-2026 de la 4.7.4)")
    print(f"Spearman: {spearman.statistic:.3f} (p = {spearman.pvalue:.3f})")
    print(f"Diferencia de Sharpe con el factor: {dif_factor:.2f} (p = {p_factor:.3f})")
    print(f"Diferencia de Sharpe con el escalado: {dif_vol:.2f} (p = {p_vol:.3f}). "
          f"Cumple el criterio 4: {dif_vol > 0 and p_vol < 0.05}")
    print(f"DSR: {f.dsr(netas['M1'], sharpes.var(), len(sharpes)):.3f} (se exige más de 0,95)",
          flush=True)

    tabla_aciertos[f"{factor} 1975-1999"] = aciertos(f.cargar(f"prediccion_{factor}_M1.csv"))
    tabla_aciertos[f"{factor} 2000-2026"] = aciertos(m1)
    f.guardar(m1, f"holdout_{factor}.csv")

# ---------------------------------------------------------------------------
# 3. Aciertos y errores
# ---------------------------------------------------------------------------

print("\nTabla 4.7.5. Aciertos y errores de M1")
print(pd.DataFrame(tabla_aciertos).to_string())
