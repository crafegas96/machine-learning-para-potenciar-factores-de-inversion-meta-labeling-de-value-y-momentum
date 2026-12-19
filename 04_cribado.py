"""Paso 4. Compuestos y cribado de las variables (apartados 3.2.2 y 4.2).

Muestra las tablas 4.2.1, 4.2.2 y 4.2.3 y guarda los diez compuestos de cada
factor. El cribado es descriptivo: no excluye ninguna variable.

Uso: python 04_cribado.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

import config as c
import funciones as f

# Variables núcleo de cada factor, con el signo previsto (tabla 3.2.1)
VARIABLES = {
    "Mom": {"bajista": -1, "Mkt_vol": -1, "Mom_vol": -1, "bajista_x_vol": -1, "Mom_ret12": 1},
    "HML": {"diferencial": 1, "HML_ret12": 1, "HML_vol": -1},
}


# ---------------------------------------------------------------------------
# Compuestos
# ---------------------------------------------------------------------------

def compuesto_de_grupo(tabla):
    """Media de las series de un grupo, todas orientadas en la misma dirección.

    El signo de cada serie es el de su peso en la primera componente principal
    del grupo: el primer vector propio de la matriz de correlaciones, que recoge
    lo que más varían juntas. Solo se estima con el descubrimiento.
    """
    correlaciones = tabla.loc[c.DESCUBRIMIENTO[0]:c.DESCUBRIMIENTO[1]].corr()
    valores, vectores = np.linalg.eigh(correlaciones)
    pesos = vectores[:, -1]             # eigh ordena de menor a mayor: el último es el principal
    if pesos.sum() < 0:                 # la orientación es arbitraria: se fija suma positiva
        pesos = -pesos
    varianza_explicada = valores[-1] / valores.sum()
    return (tabla * np.sign(pesos)).mean(axis=1), varianza_explicada


def compuestos_del_nucleo(z):
    """Compuestos del núcleo: media de sus variables por el signo previsto."""
    # El indicador bajista es 0 o 1. Se normaliza para poder promediarlo con la interacción
    bajista_z = f.zscore_expansivo(z[["bajista"]])["bajista"]
    momentum = pd.DataFrame({
        "volatilidad": (-z["Mkt_vol"] - z["Mom_vol"]) / 2,
        "estado_mercado": (-bajista_z - z["bajista_x_vol"]) / 2,
    })
    value = pd.DataFrame({"volatilidad": -z["HML_vol"], "valoracion": z["diferencial"]})
    return {"Mom": momentum, "HML": value}


# ---------------------------------------------------------------------------
# Las tres pruebas del cribado
# ---------------------------------------------------------------------------

def regresion(y, x):
    """Regresión y = a + b·x con errores de Newey y West. Devuelve b, su t y su p-valor."""
    retardos = int(4 * (len(y) / 100) ** (2 / 9))       # regla de Newey y West (1994)
    modelo = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": retardos})
    return modelo.params[1], modelo.tvalues[1], modelo.pvalues[1]


def p_de_las_sombras(y, x, t_real):
    """Proporción de sombras circulares con un |t| igual o mayor que el real."""
    n = len(x)
    # np.roll desplaza la variable k meses y pasa los últimos k al principio
    t_sombras = [regresion(y, np.roll(x, k))[1]
                 for k in range(c.MIN_DESPLAZAMIENTO, n - c.MIN_DESPLAZAMIENTO + 1)]
    return np.mean(np.abs(t_sombras) >= abs(t_real))


def terciles(x):
    """Nivel bajo, medio o alto de cada mes, con cortes calculados con el pasado."""
    if x.dropna().isin([0, 1]).all():                   # el indicador bajista tiene dos grupos
        return x.map({0: "bajo", 1: "alto"})
    historia = x.expanding(c.MIN_MESES_TERCILES)
    nivel = pd.Series("medio", index=x.index)
    nivel[x <= historia.quantile(1 / 3)] = "bajo"
    nivel[x > historia.quantile(2 / 3)] = "alto"
    return nivel.where(historia.count() >= c.MIN_MESES_TERCILES)    # vacío si falta historia


def cribar(rentabilidad, variable, signo=None):
    """Aplica las tres pruebas a una variable. `signo` es el efecto previsto."""
    # shift(1): la variable al cierre de t se compara con la rentabilidad de t+1
    tabla = pd.DataFrame({"r": rentabilidad, "x": variable.shift(1),
                          "nivel": terciles(variable).shift(1)})
    tabla = tabla.loc[c.DESCUBRIMIENTO[0]:c.DESCUBRIMIENTO[1]]
    y, x = tabla["r"].to_numpy(), tabla["x"].to_numpy()

    b, t, p = regresion(y, x)
    t_riesgo = regresion(np.abs(y), x)[1]               # solo informativa: tamaño, no dirección
    p_sombras = p_de_las_sombras(y, x, t)
    por_nivel = tabla.groupby("nivel")["r"].apply(f.sharpe).reindex(["bajo", "medio", "alto"])

    resultado = {"b": b, "t": t, "p": p, "t con |r|": t_riesgo, "p sombras": p_sombras,
                 **por_nivel.round(2)}
    if signo is not None:
        # Los cambios de Sharpe de un nivel al siguiente deben tener todos el signo previsto
        cambios = np.diff(por_nivel.dropna())
        pruebas = {"t": abs(t) >= 2 and t * signo > 0,
                   "terciles": (cambios * signo > 0).all(),
                   "sombras": p_sombras < 0.05 and t * signo > 0}
        resultado["supera"] = ", ".join(n for n, ok in pruebas.items() if ok) or "ninguna"
    return resultado


# ---------------------------------------------------------------------------
# Ejecución
# ---------------------------------------------------------------------------

factores = f.cargar("factores.csv")
nucleo = f.cargar("nucleo_z.csv")
fred = f.cargar("fred_z.csv")
grupos = f.leer_grupos(fred.columns)

# Un compuesto por cada grupo oficial de FRED-MD
compuestos_fred = pd.DataFrame(index=fred.index)
varianza = {}
for g in range(1, 9):
    series = grupos.index[grupos == g]
    compuestos_fred[f"grupo_{g}"], varianza[f"grupo_{g}"] = compuesto_de_grupo(fred[series])

# Los diez compuestos de cada factor: dos del núcleo y ocho de FRED-MD
for factor, tabla in compuestos_del_nucleo(nucleo).items():
    f.guardar(tabla.join(compuestos_fred, how="inner"), f"compuestos_{factor}.csv")

print("Tablas 4.2.1 (Mom) y 4.2.2 (HML). Variables núcleo, 1970-1999")
for factor, variables in VARIABLES.items():
    tabla = {v: cribar(factores[factor], nucleo[v], signo) for v, signo in variables.items()}
    print(f"\n{factor}")
    print(pd.DataFrame(tabla).T.drop(columns="p").to_string(float_format="{:.3f}".format))

print("\nTabla 4.2.3. Compuestos de grupo de FRED-MD, 1970-1999")
print("Varianza explicada por la primera componente:")
print(pd.Series(varianza).round(2).to_string())
for factor in ("Mom", "HML"):
    tabla = {g: cribar(factores[factor], compuestos_fred[g]) for g in compuestos_fred}
    tabla = pd.DataFrame(tabla).T
    # Corrección de Benjamini y Hochberg, porque son ocho pruebas a la vez
    tabla["p ajustado"] = multipletests(tabla["p"].astype(float), method="fdr_bh")[1]
    print(f"\n{factor}")
    print(tabla.to_string(float_format="{:.3f}".format))

print("\nCorrelaciones entre los compuestos de FRED-MD")
print(compuestos_fred.loc[c.DESCUBRIMIENTO[0]:c.DESCUBRIMIENTO[1]].corr().round(2).to_string())

# Momentum según el estado del mercado (apartado 4.2.1)
r = factores["Mom"].loc[c.DESCUBRIMIENTO[0]:c.DESCUBRIMIENTO[1]]
estado = nucleo["bajista"].shift(1)[r.index]
print("\nMomentum en los meses no bajistas (0) y bajistas (1)")
print(r.groupby(estado).agg(meses="count", media="mean", positivos=lambda x: (x > 0).mean())
      .round(3).to_string())
