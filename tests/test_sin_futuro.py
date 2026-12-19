"""Comprobación de que no se usa información futura (apartado 3.1.7).

La idea es la misma en todas las pruebas: se recortan los datos en una fecha y se repite el
cálculo. Si algún valor anterior a esa fecha cambia, es que estaba usando datos del futuro.

Uso: python -m pytest (un minuto, después de 01_descargar_datos.py)
"""

import numpy as np
import pandas as pd
import pytest

import config as c
import funciones as f

CORTES = ["1985-06", "1999-12", "2015-03"]      # último mes que se conserva


def comprobar(completo, recortado, corte):
    """Los valores hasta el corte deben ser idénticos con y sin los datos posteriores."""
    pd.testing.assert_frame_equal(completo.loc[:corte], recortado, check_exact=True)


# ---------------------------------------------------------------------------
# Datos reales
# ---------------------------------------------------------------------------

def test_fred_md():
    """Los z-scores de FRED-MD no cambian al quitar los meses posteriores."""
    vintage = c.FRED / "vintages" / f"{c.ULTIMA_VINTAGE}.csv"
    datos, tcodes = f.leer_vintage(vintage.read_bytes())
    completo = f.zscore_expansivo(f.transformar_fred(datos, tcodes))
    for corte in CORTES:
        recortado = f.zscore_expansivo(f.transformar_fred(datos.loc[:corte], tcodes))
        comprobar(completo, recortado, corte)


def test_variables_nucleo():
    """Las variables núcleo no cambian al quitar los días y los meses posteriores."""
    mensual = f.leer_french("F-F_Research_Data_Factors_CSV.zip")[["Mkt-RF", "HML", "RF"]]
    mensual = mensual.join(f.leer_french("F-F_Momentum_Factor_CSV.zip"), how="inner")
    diario = f.leer_french("F-F_Research_Data_Factors_daily_CSV.zip")[["Mkt-RF", "HML"]]
    diario = diario.join(f.leer_french("F-F_Momentum_Factor_daily_CSV.zip"), how="outer")
    bm = f.leer_french("6_Portfolios_2x3_CSV.zip", titulo="Value Weight Average of BE/ME")

    completo = f.normalizar_nucleo(f.variables_nucleo(mensual, diario, bm))
    for corte in CORTES:
        recortado = f.normalizar_nucleo(
            f.variables_nucleo(mensual.loc[:corte], diario.loc[:corte], bm.loc[:corte]))
        comprobar(completo, recortado, corte)


# ---------------------------------------------------------------------------
# Datos simulados
# ---------------------------------------------------------------------------

def datos_simulados():
    """Treinta años de rentabilidades y una variable, todo al azar."""
    azar = np.random.default_rng(0)             # semilla fija: siempre los mismos números
    meses = pd.period_range("1970-01", "1999-12", freq="M")
    tabla = pd.DataFrame({"r": azar.normal(0.5, 3, len(meses)),
                          "ret12": azar.normal(0, 1, len(meses))}, index=meses)
    tabla["y"] = (tabla["r"] > 0).astype(int)
    tabla["peso"] = tabla["r"].abs()
    return tabla


@pytest.mark.parametrize("modelo", ["tasa base", "logistica", "logistica L2", "gbm"])
def test_modelos(modelo):
    """Las predicciones hasta 1989 son las mismas aunque no existan los años siguientes."""
    tabla = datos_simulados()
    completo = f.walk_forward(tabla, ["ret12"], modelo)
    recortado = f.walk_forward(tabla.loc[:"1989-12"], ["ret12"], modelo)
    comprobar(completo, recortado, "1989-12")


def test_purga():
    """Entre el entrenamiento y la prueba de cada bloque queda un mes libre."""
    for _, entrenamiento, prueba in f.dividir_en_bloques(datos_simulados()):
        assert entrenamiento.index[-1] == prueba.index[0] - 2


def test_la_comprobacion_detecta_el_error():
    """Un z-score con la media de todo el periodo sí usa el futuro: debe fallar."""
    def zscore_incorrecto(tabla):
        return (tabla - tabla.mean()) / tabla.std()

    tabla = datos_simulados()[["ret12"]]
    completo, recortado = zscore_incorrecto(tabla), zscore_incorrecto(tabla.loc[:"1989-12"])
    with pytest.raises(AssertionError):
        comprobar(completo, recortado, "1989-12")
