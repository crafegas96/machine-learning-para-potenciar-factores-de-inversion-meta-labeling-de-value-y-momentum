"""Paso 1. Descarga los datos originales (apartado 3.1.1 de la memoria).

Los ficheros que ya existen no se vuelven a descargar. French solo publica la
última versión de sus ficheros: si se descargan más tarde, los resultados pueden
cambiar ligeramente respecto a los de la memoria, que usa la de septiembre de 2026.

Uso: python 01_descargar_datos.py
"""

import pandas as pd
import requests

import config as c

URL_FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FICHEROS_FRENCH = [
    "F-F_Research_Data_Factors_CSV.zip",        # HML, Mkt-RF y RF mensuales
    "F-F_Momentum_Factor_CSV.zip",              # Mom mensual
    "F-F_Research_Data_Factors_daily_CSV.zip",  # HML y Mkt-RF diarios
    "F-F_Momentum_Factor_daily_CSV.zip",        # Mom diario
    "6_Portfolios_2x3_CSV.zip",                 # B/M de las seis carteras
]

URL_FRED = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/"
FICHEROS_FRED = {
    "FRED-MD_vintages_1999-08_2014-12.zip": "historical_fred-md.zip",
    "FRED-MD_vintages_2015-01_2025-12.zip": "historical-vintages-of-fred-md-2015-01-to-2025-12.zip",
    "FRED-MD_appendix.zip": "fred-md_appendix0324.zip",
}


def descargar(url, destino):
    """Guarda la URL en `destino`. Devuelve False si el fichero no está disponible."""
    if destino.exists():
        return True
    respuesta = requests.get(url, timeout=300)
    # La Reserva Federal devuelve una página web cuando el fichero no existe, así que
    # se comprueba el principio del contenido: "PK" en un zip y "sasdate" en una vintage
    inicio = b"PK" if destino.suffix == ".zip" else b"sasdate"
    if respuesta.status_code != 200 or not respuesta.content.startswith(inicio):
        return False
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(respuesta.content)
    print("Descargado:", destino.name)
    return True


for fichero in FICHEROS_FRENCH:
    if not descargar(URL_FRENCH + fichero, c.FRENCH / fichero):
        print("No disponible:", fichero)

for fichero, nombre_web in FICHEROS_FRED.items():
    if not descargar(URL_FRED + nombre_web, c.FRED / fichero):
        print("No disponible:", fichero)

# Las vintages de 2026 se publican sueltas. Si hay una versión corregida ("rev") se
# usa esa: la original de agosto de 2026 tenía la cabecera desplazada (apartado 3.1.4)
for mes in pd.period_range("2026-01", c.ULTIMA_VINTAGE, freq="M"):
    destino = c.FRED / "vintages" / f"{mes}.csv"
    nombres = [f"{mes.year}-rev-{mes.month:02d}-md.csv", f"{mes}-md.csv", f"{mes}.csv"]
    if not any(descargar(URL_FRED + "monthly/" + nombre, destino) for nombre in nombres):
        print("No disponible: vintage", mes)

print("Datos completos en", c.RAIZ / "data" / "raw")
