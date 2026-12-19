"""Paso 3. Vintages de FRED-MD y panel en tiempo real (apartados 3.1.4, 3.1.6 y 4.1.5).

Revisa todas las vintages y prepara el panel del holdout: la fila de cada mes se
calcula solo con la vintage publicada ese mes, es decir, con lo que se sabía
entonces. No utiliza las rentabilidades de los factores.

El modelo que llegó al holdout no usa FRED-MD, así que los scripts siguientes no
necesitan este panel.

Uso: python 03_tiempo_real.py (tarda unos cinco minutos)
"""

import zipfile

import pandas as pd

import config as c
import funciones as f


def leer_todas_las_vintages():
    """Contenido de todas las vintages, en un diccionario ordenado por mes."""
    contenidos = {}
    for fichero in c.FRED.glob("FRED-MD_vintages*.zip"):
        with zipfile.ZipFile(fichero) as z:
            for ruta in z.namelist():
                if ruta.endswith(".csv"):
                    contenidos[mes_de_la_vintage(ruta)] = z.read(ruta)
    for ruta in (c.FRED / "vintages").glob("*.csv"):
        contenidos[mes_de_la_vintage(ruta.name)] = ruta.read_bytes()
    return dict(sorted(contenidos.items()))


def mes_de_la_vintage(ruta):
    """Mes de una vintage a partir de las cifras de su nombre (p. ej. 2024m03)."""
    cifras = "".join(letra for letra in ruta.split("/")[-1] if letra.isdigit())
    return pd.Period(f"{cifras[:4]}-{cifras[4:6]}", freq="M")


def mal_etiquetadas(datos, anteriores):
    """Columnas que contienen los datos de otra serie de la vintage anterior.

    De una vintage a la siguiente, la mayoría de los valores no cambian. Si una
    columna no coincide consigo misma pero sí con otra, su nombre es incorrecto.
    """
    marcadas = []
    for serie in datos.columns.intersection(anteriores.columns):
        # Proporción de meses en los que la columna es igual a cada una de las anteriores
        iguales = anteriores.eq(datos[serie], axis=0).sum() / datos[serie].count()
        if iguales[serie] < 0.5 and iguales.max() > 0.5:
            marcadas.append(serie)
    return marcadas


def fila_en_tiempo_real(datos, tcodes, mes):
    """z-scores de un mes, calculados solo con la vintage de ese mes."""
    # La vintage acaba en t-1. Se añade la fila t, que el retraso rellena con el dato de t-1
    datos = datos.reindex(pd.period_range(datos.index[0], mes, freq="M"))
    tabla = f.transformar_fred(datos, tcodes)
    return {serie: f.zscore(tabla[serie].to_numpy()) for serie in tabla
            if pd.notna(tabla[serie].iloc[-1]) and tabla[serie].count() >= c.MIN_MESES}


# ---------------------------------------------------------------------------
# 1. Revisión de las vintages y panel del holdout
# ---------------------------------------------------------------------------

revisado = f.cargar("fred_z.csv")       # panel del descubrimiento, con datos revisados
series = revisado.columns
contenidos = leer_todas_las_vintages()
ultimos_tcodes = f.leer_vintage(contenidos[pd.Period(c.ULTIMA_VINTAGE)])[1]

meses = list(contenidos)
assert meses == list(pd.period_range(meses[0], meses[-1], freq="M"))      # no falta ninguna
print(f"Vintages: {len(meses)}, de {meses[0]} a {meses[-1]}")

filas = {}              # z-scores de cada mes del holdout
ausentes = {}           # series que no aparecen en la vintage de cada mes
anteriores = None       # datos de la vintage anterior
for mes, contenido in contenidos.items():
    datos, tcodes = f.leer_vintage(contenido)

    assert datos.columns.is_unique and datos.index.is_unique
    assert datos.index[-1] == mes - 1                   # el último dato es del mes anterior
    comunes = series.intersection(datos.columns)
    assert (tcodes[comunes] == ultimos_tcodes[comunes]).all()             # mismos tcodes
    if anteriores is not None:
        assert mal_etiquetadas(datos, anteriores) == []
    anteriores = datos

    if pd.Period(c.HOLDOUT[0]) <= mes <= pd.Period(c.HOLDOUT[1]):
        filas[mes] = fila_en_tiempo_real(datos[comunes], tcodes, mes)
        ausentes[mes] = series.difference(datos.columns)

panel = pd.DataFrame(filas, index=series).T         # una fila por mes y una columna por serie
f.guardar(panel, "fred_tiempo_real.csv")

# ---------------------------------------------------------------------------
# 2. Series ausentes y efecto de las revisiones (apartado 4.1.5)
# ---------------------------------------------------------------------------

meses_ausente = pd.Series([s for lista in ausentes.values() for s in lista]).value_counts()
print(f"Panel: {len(panel)} meses y {len(series)} series")
print("Series ausentes en alguna vintage:", len(meses_ausente))
print("Series ausentes 15 años o más:", (meses_ausente >= 15 * 12).sum())
print(f"Celdas sin z-score: {panel.isna().to_numpy().mean():.1%}")

correlacion = panel.corrwith(revisado.loc[panel.index]).sort_values()
print(f"\nCorrelación mediana con los datos revisados: {correlacion.median():.3f}")
print("Series con correlación inferior a 0,8:", (correlacion < 0.8).sum())
print(correlacion.head(4).round(2).to_string())
