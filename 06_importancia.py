"""Paso 6. Importancia de los compuestos y poda (apartados 3.3.7 y 4.4).

Muestra las tablas 4.4.1 y 4.4.2 y los datos del texto del apartado 4.4.

Uso: python 06_importancia.py (unos minutos, después de 05_escalera.py)
"""

import numpy as np
import pandas as pd
import shap
from scipy.stats import ttest_rel

import config as c
import funciones as f


def importancias(tabla, variables, modelo):
    """MDA: caída media del AUC al desplazar cada variable en la prueba, sin reentrenar.

    Devuelve una fila por variable y una columna por bloque.
    """
    resultado = {}
    for ano, entrenamiento, prueba in f.dividir_en_bloques(tabla):
        entrenado = f.entrenar(entrenamiento, variables, modelo)

        def auc_con(X):
            return f.auc({"y": prueba["y"], "prob": entrenado.predict_proba(X)[:, 1]})

        original = auc_con(prueba[variables])
        caida = {}
        for v in variables:
            desplazados = []
            for k in range(1, len(prueba)):         # todos los desplazamientos posibles
                X = prueba[variables].copy()
                X[v] = np.roll(X[v], k)
                desplazados.append(auc_con(X))
            caida[v] = original - np.mean(desplazados)
        resultado[ano] = caida
    return pd.DataFrame(resultado)


def mda_y_poda(tabla, compuestos, modelo):
    """Importancia de cada variable y lista de compuestos que se conservan."""
    # Sombras: copias desplazadas de los tres primeros compuestos. Como no tienen relación con
    # la rentabilidad de su mes, muestran qué importancia puede aparecer por azar
    tabla, sombras = tabla.copy(), []
    for v, k in zip(compuestos, c.SOMBRAS_PODA):
        tabla[f"sombra_{v}"] = np.roll(tabla[v], k)
        sombras.append(f"sombra_{v}")

    por_bloque = importancias(tabla, ["ret12"] + compuestos + sombras, modelo)
    # 15 valores: tres sombras en cinco bloques
    umbral = np.quantile(por_bloque.loc[sombras], 0.95)
    resumen = pd.DataFrame({"media": por_bloque.mean(axis=1),
                            "bloques > 0": (por_bloque > 0).sum(axis=1)})
    # Se conserva si es positiva de media y en la mayoría de los bloques, y supera el umbral
    conservar = ((resumen["media"] > 0) & (resumen["bloques > 0"] >= 3)
                 & (resumen["media"] > umbral))
    conservados = [v for v in compuestos if conservar[v]]
    return por_bloque, resumen, umbral, conservados


def valores_shap(tabla, variables):
    """SHAP del GBM en los meses de prueba: importancia y dirección por bloque."""
    importancia, direccion = {}, {}
    for ano, entrenamiento, prueba in f.dividir_en_bloques(tabla):
        gbm = f.entrenar(entrenamiento, variables, "gbm")
        # Un valor por mes y variable: cuánto sube o baja la predicción, en log-odds
        valores = shap.TreeExplainer(gbm).shap_values(prueba[variables])
        valores = pd.DataFrame(valores, index=prueba.index, columns=variables)
        importancia[ano] = valores.abs().mean()
        # Correlación de Spearman, que es la correlación entre los rangos. Es positiva si la
        # predicción sube cuando sube la variable y queda vacía si el modelo no la usa
        direccion[ano] = prueba[variables].rank().corrwith(valores.rank())
    return pd.DataFrame(importancia), pd.DataFrame(direccion)


# Importancia y poda de M2 con L2, el modelo lineal con los diez compuestos (tabla 4.4.1)
for factor in ("Mom", "HML"):
    compuestos = c.COMPUESTOS_NUCLEO[factor] + c.COMPUESTOS_FRED
    tabla = f.datos_del_modelo(factor).loc[c.DESCUBRIMIENTO[0]:c.DESCUBRIMIENTO[1]]
    por_bloque, resumen, umbral, conservados = mda_y_poda(tabla, compuestos, "logistica L2")
    print(f"\n{factor}. Tabla 4.4.1. Importancia en M2 con L2")
    print(resumen.join(por_bloque).round(3).to_string())
    print(f"Percentil 95 de las sombras: {umbral:.3f}")
    print(f"Compuestos que se conservan: {conservados}", flush=True)

# Análisis exploratorio del GBM de value (apartado 4.4.3). `tabla` y `compuestos` son los de value
por_bloque, resumen, umbral, conservados = mda_y_poda(tabla, compuestos, "gbm")
importancia, direccion = valores_shap(tabla, ["ret12"] + compuestos)
resumen["SHAP"] = importancia.mean(axis=1)
resumen["SHAP +"] = (direccion > 0).sum(axis=1)
resumen["SHAP -"] = (direccion < 0).sum(axis=1)
# Estable: entre las tres primeras en tres bloques y con el mismo signo en cuatro
entre_las_tres = (importancia.rank(ascending=False) <= 3).sum(axis=1)
mismo_signo = resumen[["SHAP +", "SHAP -"]].max(axis=1)
resumen["estable"] = (entre_las_tres >= 3) & (mismo_signo >= 4)
print("\nGBM de value. Tabla 4.4.2. MDA y SHAP")
print(resumen.round(3).to_string())
print(f"Percentil 95 de las sombras: {umbral:.3f}")
print(f"Compuestos que se conservan: {conservados}")
print("\nMDA por bloque")
print(por_bloque.round(3).to_string())
print("\nDirección del SHAP por bloque")
print(direccion.round(2).to_string())

# El mapa de regímenes necesita dos compuestos conservados y que los dos primeros sean estables
principales = resumen.loc[conservados, "media"].nlargest(2).index
hay_mapa = len(principales) == 2 and resumen.loc[principales, "estable"].all()
print(f"\nCompuestos principales: {list(principales)}. Se construye el mapa: {hay_mapa}")

# El último bloque del GBM completo
gbm = f.cargar("prediccion_HML_GBM.csv")
ultimo = gbm[gbm["bloque"] == 1995]
print(f"1995-1999: AUC {f.auc(ultimo):.3f}, meses con probabilidad mayor que 0,5: "
      f"{(ultimo['prob'] > 0.5).sum()}, meses positivos: {ultimo['y'].mean():.0%}")

# GBM reentrenado solo con los compuestos conservados
variables = ["ret12"] + conservados
podado = f.walk_forward(tabla, variables, "gbm")
f.guardar(podado, "prediccion_HML_GBM_podado.csv")
sombras = f.auc_de_las_sombras(tabla, "gbm", variables, variables)
m1 = f.cargar("prediccion_HML_M1.csv")
bloques, bloques_m1 = f.auc_por_bloque(podado), f.auc_por_bloque(m1)
print("\nGBM reentrenado tras la poda")
print(f"AUC {f.auc(podado):.3f} (percentil 95 de las sombras: {np.quantile(sombras, 0.95):.3f})")
print(f"Log-loss {f.perdida(podado):.3f}")
print(f"Mejora a M1 en {(bloques > bloques_m1).sum()} bloques, "
      f"p = {ttest_rel(bloques, bloques_m1, alternative='greater').pvalue:.3f}")
for nombre, prediccion in {"GBM tras la poda": podado, "M1": m1}.items():
    neta = f.rentabilidad_neta(prediccion["r"], f.posicion_umbral(prediccion["prob"]))
    print(f"Sharpe neto de {nombre}: {f.sharpe(neta):.2f}")
