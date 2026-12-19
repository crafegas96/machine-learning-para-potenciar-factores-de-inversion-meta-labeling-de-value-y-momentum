"""Parámetros del trabajo. Todos los scripts los leen de aquí."""

from pathlib import Path

# Carpetas de datos (Git las ignora: los datos se descargan)
RAIZ = Path(__file__).parent
FRENCH = RAIZ / "data" / "raw" / "french"
FRED = RAIZ / "data" / "raw" / "fred_md"
PREPARADOS = RAIZ / "data" / "preparados"

# Periodos (apartado 3.1.5). Son los meses de la rentabilidad que se predice
DESCUBRIMIENTO = ("1970-01", "1999-12")
HOLDOUT = ("2000-01", "2026-09")
PRIMER_BLOQUE = 1975        # primer año de prueba de la validación (apartado 3.3.3)
ANOS_BLOQUE = 5

# Última vintage de FRED-MD: es la que se usa en el descubrimiento (apartado 3.1.4)
ULTIMA_VINTAGE = "2026-10"

# Preparación de las variables (apartado 3.1.6)
MIN_MESES = 120             # diez años de historia antes del primer z-score
PERCENTILES = (0.01, 0.99)  # límites de la winsorización
MESES_SUAVIZADO = 3
RETRASO = 1                 # meses de retraso de publicación de FRED-MD

# Series sin diez años de datos al inicio del descubrimiento (apartado 3.1.6)
SERIES_EXCLUIDAS = [
    "UMCSENTx",       # sentimiento del consumidor
    "ACOGNO",         # pedidos de bienes de consumo
    "TWEXAFEGSMTHx",  # tipo de cambio efectivo del dólar
    "VIXCLSx",        # VIX
    "ANDENOx",        # pedidos de bienes de equipo no militares
]

# Variables núcleo (apartado 3.2.1)
DIAS_VOLATILIDAD = 126      # unos seis meses de días hábiles
DIAS_POR_MES = 21           # pasa la volatilidad diaria a mensual
MESES_TENDENCIA = 12        # rentabilidad reciente del factor
MESES_MERCADO = 24          # rentabilidad del mercado que define el mercado bajista

# Cribado y sombras circulares (apartados 3.2.2 y 3.3.5)
MIN_DESPLAZAMIENTO = 36     # desplazamiento mínimo de las sombras, en meses
MIN_MESES_TERCILES = 60     # historia mínima para calcular los cortes de los terciles

# Meta-modelos (apartados 3.3.3 a 3.3.6). Se fijaron antes de estimar los modelos
PURGA = 1                   # meses que se dejan fuera entre entrenamiento y prueba
C_L2 = 1.0                  # penalización de la logística L2 (más pequeño, más penalización)
GBM = {
    "n_estimators": 100,    # número de árboles
    "max_depth": 2,         # niveles de cada árbol
    "min_samples_leaf": 20, # meses como mínimo en cada hoja
    "learning_rate": 0.05,  # cuánto corrige cada árbol a los anteriores
    "random_state": 0,      # semilla fija, para que el resultado se pueda repetir
}

# Compuestos de cada factor: dos del núcleo y uno por cada grupo de FRED-MD (apartado 3.2.2)
COMPUESTOS_NUCLEO = {"Mom": ["volatilidad", "estado_mercado"], "HML": ["volatilidad", "valoracion"]}
COMPUESTOS_FRED = [f"grupo_{g}" for g in range(1, 9)]

# Importancia y poda (apartado 3.3.7)
SOMBRAS_PODA = [60, 120, 180]   # meses que se desplazan los tres compuestos sombra

# Estrategia (apartado 3.3.8)
COSTE = 0.10                # 10 puntos básicos por cambiar toda la posición, en porcentaje

# Control del sobreajuste (apartados 3.4.3 a 3.4.5)
PRUEBAS_CRIBADO = 293       # contrastes de las tres primeras versiones del cribado
BLOQUES_PBO = 16            # partes en que se dividen los 300 meses para la PBO
