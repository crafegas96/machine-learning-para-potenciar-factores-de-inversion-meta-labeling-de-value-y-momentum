"""Paso 5. Modelo ingenuo y escalera de meta-modelos (apartados 3.3 y 4.3).

Muestra las tablas 4.3.1, 4.3.2 y 4.3.3 y guarda las predicciones de cada
escalón para los scripts siguientes.

Uso: python 05_escalera.py (unos 25 minutos, porque repite la validación con 289 sombras)
"""

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import log_loss, roc_auc_score

import config as c
import funciones as f

NUCLEO = {"Mom": ["volatilidad", "estado_mercado"], "HML": ["volatilidad", "valoracion"]}
FRED = [f"grupo_{g}" for g in range(1, 9)]


def escalones(factor):
    """Modelo y variables de cada escalón (tabla 3.3.1)."""
    compuestos = NUCLEO[factor] + FRED
    interacciones = [f"{v}_x_ret12" for v in compuestos]
    return {
        "M1": ("logistica", ["ret12"]),
        "M2": ("logistica", ["ret12"] + NUCLEO[factor]),
        "M2 con L2": ("logistica L2", ["ret12"] + compuestos),
        "M3 con L2": ("logistica L2", ["ret12"] + compuestos + interacciones),
        "GBM": ("gbm", ["ret12"] + compuestos),
    }


def anadir_interacciones(tabla, compuestos):
    """Añade el producto de cada compuesto por la rentabilidad a doce meses."""
    tabla = tabla.copy()
    for v in compuestos:
        tabla[f"{v}_x_ret12"] = tabla[v] * tabla["ret12"]
    return tabla


def auc_de_las_sombras(tabla, modelo, variables, desplazadas, compuestos):
    """AUC de la validación completa con las columnas `desplazadas` movidas k meses."""
    resultado = []
    for k in range(c.MIN_DESPLAZAMIENTO, len(tabla) - c.MIN_DESPLAZAMIENTO + 1):
        sombra = tabla.copy()
        sombra[desplazadas] = np.roll(tabla[desplazadas], k, axis=0)
        sombra = anadir_interacciones(sombra, compuestos)
        resultado.append(f.auc(f.walk_forward(sombra, variables, modelo)))
    return np.array(resultado)


def auc_por_bloque(prediccion):
    return pd.Series({bloque: f.auc(p) for bloque, p in prediccion.groupby("bloque")})


def perdida(prediccion):
    """Log-loss: mide si las probabilidades son correctas. Cuanto menor, mejor."""
    return log_loss(prediccion["y"], prediccion["prob"], labels=[0, 1])


for factor in ("Mom", "HML"):
    compuestos = NUCLEO[factor] + FRED
    tabla = f.datos_del_modelo(factor).join(f.cargar(f"compuestos_{factor}.csv").shift(1))
    tabla = anadir_interacciones(tabla, compuestos).loc[c.DESCUBRIMIENTO[0]:c.DESCUBRIMIENTO[1]]

    # Tasa base: un modelo sin variables, que sirve de referencia para el log-loss
    base = f.walk_forward(tabla, [], "tasa base")

    filas, bloques = {}, {}
    for nombre, (modelo, variables) in escalones(factor).items():
        prediccion = f.walk_forward(tabla, variables, modelo)
        f.guardar(prediccion, f"prediccion_{factor}_{nombre.replace(' ', '_')}.csv")
        auc = f.auc(prediccion)
        bloques[nombre] = auc_por_bloque(prediccion)

        # Puerta de calidad: el AUC debe superar el percentil 95 de las sombras
        a_desplazar = ["ret12"] + (compuestos if nombre != "M1" else [])
        sombras = auc_de_las_sombras(tabla, modelo, variables, a_desplazar, compuestos)
        fila = {"AUC": auc, "p95 sombras": np.quantile(sombras, 0.95),
                "p": np.mean(sombras >= auc), "puerta": auc > np.quantile(sombras, 0.95)}

        # Calibración: mejor que una probabilidad del 50% y que la tasa base
        fila["log-loss"], fila["tasa base"] = perdida(prediccion), perdida(base)
        fila["calibrado"] = fila["log-loss"] < min(np.log(2), fila["tasa base"])

        # Bloque favorable: AUC mayor que 0,5 y log-loss menor que el de la tasa base
        fila["favorables"] = sum(
            f.auc(p) > 0.5 and perdida(p) < perdida(base[base["bloque"] == bloque])
            for bloque, p in prediccion.groupby("bloque"))

        if nombre == "M1":
            auc_m1 = auc
            aceptado = "M1"             # último escalón aceptado
            # Resultados del modelo ingenuo que solo se comentan en el texto
            print(f"\n{factor}. Modelo ingenuo")
            ponderado = roc_auc_score(prediccion["y"], prediccion["prob"],
                                      sample_weight=prediccion["peso"])
            print(f"AUC ponderado: {ponderado:.3f}")
            print("Meses fuera:", [str(m) for m in prediccion.index[prediccion["prob"] <= 0.5]])
            # Signo: si la probabilidad sube o baja con la rentabilidad a doce meses
            signos = [int(np.sign(p["prob"].corr(tabla["ret12"])))
                      for _, p in prediccion.groupby("bloque")]
            print("Signo de la relación en cada bloque:", signos)
        else:
            # Criterios 1 y 2: mejora frente a M1 y frente a las sombras del régimen, en las que
            # solo se desplazan los compuestos y no la rentabilidad a doce meses
            sombras = auc_de_las_sombras(tabla, modelo, variables, compuestos, compuestos)
            fila["mejora"] = auc - auc_m1
            fila["p95 mejora"] = np.quantile(sombras, 0.95) - auc_m1
            # Criterio 3: número de bloques en los que mejora a M1
            fila["bloques mejor"] = (bloques[nombre] > bloques["M1"]).sum()
            # Para subir: mejorar al último aceptado en la mayoría de los bloques y p < 0,05
            # en un t-test emparejado de los AUC por bloque
            fila["t"], fila["p t-test"] = ttest_rel(bloques[nombre], bloques[aceptado],
                                                    alternative="greater")
            mayoria = (bloques[nombre] > bloques[aceptado]).sum() >= 3
            fila["sube"] = mayoria and fila["p t-test"] < 0.05
            if fila["sube"]:
                aceptado = nombre
        filas[nombre] = fila

    print(f"\n{factor}. Tablas 4.3.1 (fila M1) y 4.3.2")
    print(pd.DataFrame(filas).T.to_string(float_format="{:.3f}".format))
    print(f"\n{factor}. Tabla 4.3.3. AUC por bloque")
    print(pd.DataFrame(bloques).T.round(3).to_string())
    print(f"\n{factor}. Escalón aceptado: {aceptado}", flush=True)
