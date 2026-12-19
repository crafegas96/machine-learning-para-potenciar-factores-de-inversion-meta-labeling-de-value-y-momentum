"""Funciones que utilizan varios scripts.

Convenciones: las rentabilidades están en porcentaje, el índice de las tablas es
el mes y la fila del mes t solo contiene información conocida al cierre de t.
"""

import io
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import config as c


# ---------------------------------------------------------------------------
# Lectura de los ficheros (apartado 3.1.1)
# ---------------------------------------------------------------------------

def leer_french(fichero, titulo=""):
    """Lee una tabla mensual o diaria de un zip de la Kenneth French Data Library.

    Los ficheros tienen texto y varias tablas. Se lee la primera tabla que hay
    después de `titulo`: las filas seguidas que empiezan por una fecha, que tiene 6
    cifras si es un mes (AAAAMM) y 8 si es un día (AAAAMMDD).
    """
    with zipfile.ZipFile(c.FRENCH / fichero) as z:
        texto = z.read(z.namelist()[0]).decode("latin-1")
    texto = texto[texto.index(titulo):]     # quita lo que hay antes del título

    # Se recorre el fichero línea a línea, separando los campos por comas
    filas = []
    for linea in texto.splitlines():
        campos = [campo.strip() for campo in linea.split(",")]
        if campos[0].isdigit() and len(campos[0]) in (6, 8):
            filas.append(campos)        # fila de datos: empieza por una fecha
        elif filas:
            break                       # la tabla ha terminado
        elif campos[0] == "":
            columnas = campos[1:]       # la cabecera: su primer campo está vacío

    fechas = [fila[0] for fila in filas]
    tabla = pd.DataFrame([fila[1:] for fila in filas], columns=columnas).astype(float)
    if len(fechas[0]) == 6:
        tabla.index = pd.to_datetime(fechas, format="%Y%m").to_period("M")
    else:
        tabla.index = pd.to_datetime(fechas, format="%Y%m%d")
    return tabla


def leer_vintage(contenido):
    """Lee una vintage de FRED-MD. Devuelve los datos y el tcode de cada serie."""
    tabla = pd.read_csv(io.BytesIO(contenido), index_col=0, encoding="latin-1")
    tabla.columns = tabla.columns.str.strip()
    tabla = tabla[tabla.index.notna()]      # quita las filas vacías
    tcodes = tabla.iloc[0].astype(int)      # la primera fila contiene los tcodes
    datos = tabla.iloc[1:].astype(float)
    datos.index = pd.to_datetime(datos.index, format="%m/%d/%Y").to_period("M")
    return datos, tcodes


def leer_grupos(series):
    """Grupo oficial (1 a 8) de cada serie, según el apéndice de FRED-MD."""
    with zipfile.ZipFile(c.FRED / "FRED-MD_appendix.zip") as z:
        tablas = [pd.read_csv(z.open(f"FRED-MD Appendix/FRED-MD_{version}_appendix.csv"),
                              encoding="latin-1")
                  for version in ("updated", "historic")]
    apendice = pd.concat(tablas)
    grupos = pd.Series(apendice["group"].values, index=apendice["fred"].str.strip())
    # Si una serie está en las dos versiones, se queda la primera, la actualizada
    grupos = grupos[~grupos.index.duplicated()]
    # Esta serie no está en el apéndice. Se asigna al grupo de las series contiguas
    grupos["IPB51222S"] = 1
    return grupos[series].astype(int)


def guardar(tabla, nombre):
    """Guarda una tabla preparada para que la lean los scripts siguientes."""
    c.PREPARADOS.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(c.PREPARADOS / nombre)


def cargar(nombre):
    """Lee una tabla mensual preparada, sin perder decimales."""
    tabla = pd.read_csv(c.PREPARADOS / nombre, index_col=0, float_precision="round_trip")
    tabla.index = pd.PeriodIndex(tabla.index, freq="M")
    return tabla


# ---------------------------------------------------------------------------
# Preparación de FRED-MD (apartado 3.1.6)
# ---------------------------------------------------------------------------

def aplicar_tcode(x, tcode):
    """Transformación de McCracken y Ng que hace estacionaria una serie.

    diff() resta el valor del mes anterior. La diferencia de logaritmos es,
    aproximadamente, la variación en tanto por uno.
    """
    if tcode == 1:                          # sin cambios
        return x
    if tcode == 2:                          # cambio mensual
        return x.diff()
    if tcode == 3:                          # cambio del cambio
        return x.diff().diff()
    if tcode == 4:                          # logaritmo
        return np.log(x)
    if tcode == 5:                          # crecimiento mensual
        return np.log(x).diff()
    if tcode == 6:                          # cambio del crecimiento
        return np.log(x).diff().diff()
    if tcode == 7:                          # cambio de la variación porcentual
        return (x / x.shift(1) - 1).diff()
    raise ValueError(f"tcode desconocido: {tcode}")


def zscore(historia):
    """z-score del último valor de una serie, winsorizada a sus percentiles 1 y 99."""
    historia = historia[~np.isnan(historia)]                # quita los meses sin dato
    minimo, maximo = np.quantile(historia, c.PERCENTILES)   # percentiles 1 y 99
    historia = np.clip(historia, minimo, maximo)            # recorta los valores extremos
    # Distancia del último valor a la media, en desviaciones típicas
    return (historia[-1] - historia.mean()) / historia.std(ddof=1)


def zscore_expansivo(tabla):
    """z-score de cada mes, calculado solo con los datos hasta ese mes.

    `expanding` repite el cálculo con una ventana que crece mes a mes y que
    necesita al menos diez años de datos.
    """
    return tabla.expanding(min_periods=c.MIN_MESES).apply(zscore, raw=True)


def transformar_fred(datos, tcodes):
    """Pasos 1 a 5 de la preparación de una vintage de FRED-MD."""
    datos = datos.drop(columns=c.SERIES_EXCLUIDAS, errors="ignore")               # 1. selección
    tabla = pd.DataFrame({s: aplicar_tcode(datos[s], tcodes[s]) for s in datos})  # 2. tcode
    tabla = tabla.shift(c.RETRASO)                          # 3. en t se conoce el dato de t-1
    tabla = tabla.ffill()                                   # 4. huecos: último valor conocido
    return tabla.rolling(c.MESES_SUAVIZADO).mean()          # 5. media de tres meses


# ---------------------------------------------------------------------------
# Variables núcleo (apartado 3.2.1)
# ---------------------------------------------------------------------------

def rentabilidad_acumulada(r, meses):
    """Rentabilidad compuesta de los últimos `meses` meses.

    Las rentabilidades se componen multiplicando (1 + r). Con logaritmos, ese
    producto se convierte en una suma móvil, y la exponencial lo deshace.
    """
    return (np.exp(np.log(1 + r / 100).rolling(meses).sum()) - 1) * 100


def volatilidad(diaria):
    """Desviación típica de los últimos 126 días hábiles, en escala mensual."""
    # Multiplicar por la raíz de 21 pasa la volatilidad de un día a la de un mes
    desviacion = diaria.dropna().rolling(c.DIAS_VOLATILIDAD).std() * np.sqrt(c.DIAS_POR_MES)
    # De cada mes se toma el valor del último día, que se conoce al cierre
    return desviacion.groupby(desviacion.index.to_period("M")).last()


def diferencial_valoracion(bm):
    """Logaritmo del B/M medio de las carteras baratas menos el de las caras."""
    baratas = bm[["SMALL HiBM", "BIG HiBM"]].mean(axis=1)
    caras = bm[["SMALL LoBM", "BIG LoBM"]].mean(axis=1)
    return np.log(baratas) - np.log(caras)


def variables_nucleo(mensual, diario, bm):
    """Variables núcleo en sus unidades, una fila por mes."""
    v = pd.DataFrame(index=mensual.index)
    v["HML_ret12"] = rentabilidad_acumulada(mensual["HML"], c.MESES_TENDENCIA)
    v["Mom_ret12"] = rentabilidad_acumulada(mensual["Mom"], c.MESES_TENDENCIA)
    v["HML_vol"] = volatilidad(diario["HML"])
    v["Mom_vol"] = volatilidad(diario["Mom"])
    v["Mkt_vol"] = volatilidad(diario["Mkt-RF"])
    # Rentabilidad total del mercado: se vuelve a sumar el tipo sin riesgo
    v["Mkt_ret24"] = rentabilidad_acumulada(mensual["Mkt-RF"] + mensual["RF"], c.MESES_MERCADO)
    # 1 si el mercado ha caído y 0 si no. Queda vacío en los primeros 24 meses
    v["bajista"] = (v["Mkt_ret24"] < 0).astype(float).where(v["Mkt_ret24"].notna())
    v["diferencial"] = diferencial_valoracion(bm)
    return v


def normalizar_nucleo(v):
    """z-scores de las variables continuas. El indicador bajista se deja en 0 o 1."""
    z = zscore_expansivo(v.drop(columns="bajista"))
    z["bajista"] = v["bajista"]
    z["bajista_x_vol"] = v["bajista"] * z["Mkt_vol"]        # cero fuera del mercado bajista
    return z


# ---------------------------------------------------------------------------
# Meta-modelos y validación (apartado 3.3)
# ---------------------------------------------------------------------------

def datos_del_modelo(factor):
    """Tabla para entrenar el meta-modelo de un factor, una fila por mes.

    La fila de un mes tiene su rentabilidad, que es lo que se predice, y las
    variables del mes anterior, que son las que se conocen al decidir.
    """
    tabla = pd.DataFrame({"r": cargar("factores.csv")[factor]})
    # Meta-etiqueta: 1 si la rentabilidad es positiva y 0 si no
    tabla["y"] = (tabla["r"] > 0).astype(int)
    # Peso: tamaño de la rentabilidad entre la volatilidad del factor. Solo para entrenar
    tabla["peso"] = tabla["r"].abs() / cargar("nucleo.csv")[f"{factor}_vol"].shift(1)
    tabla["ret12"] = cargar("nucleo_z.csv")[f"{factor}_ret12"].shift(1)
    return tabla


def predecir(entrenamiento, prueba, variables, modelo):
    """Entrena un modelo y devuelve la probabilidad de cada mes de prueba.

    Modelos: "tasa base" (sin variables), "logistica", "logistica L2" y "gbm".
    """
    y = entrenamiento["y"]
    pesos = entrenamiento["peso"] / entrenamiento["peso"].mean()        # media igual a 1
    if modelo == "tasa base":
        return np.average(y, weights=pesos)         # proporción de meses positivos

    X, X_prueba = entrenamiento[variables], prueba[variables]
    if modelo == "gbm":
        clasificador = GradientBoostingClassifier(**c.GBM)
    else:
        # Misma escala para todas las variables, calculada solo con el entrenamiento
        media, desviacion = X.mean(), X.std(ddof=0)
        X, X_prueba = (X - media) / desviacion, (X_prueba - media) / desviacion
        # Con C infinito no hay penalización
        clasificador = LogisticRegression(C=c.C_L2 if modelo == "logistica L2" else np.inf,
                                          max_iter=1000)
    clasificador.fit(X, y, sample_weight=pesos)
    return clasificador.predict_proba(X_prueba)[:, 1]       # columna 1: probabilidad de y = 1


def walk_forward(tabla, variables, modelo, primer_ano=c.PRIMER_BLOQUE, purga=c.PURGA):
    """Predice cada bloque de cinco años con un modelo entrenado solo con el pasado."""
    bloques = []
    for ano in range(primer_ano, tabla.index[-1].year + 1, c.ANOS_BLOQUE):
        # El entrenamiento crece en cada bloque y acaba un mes antes de la prueba (purga)
        entrenamiento = tabla[tabla.index < pd.Period(f"{ano}-01") - purga]
        prueba = tabla.loc[str(ano):str(ano + c.ANOS_BLOQUE - 1)]
        prediccion = prueba[["r", "y", "peso"]].copy()
        prediccion["prob"] = predecir(entrenamiento, prueba, variables, modelo)
        prediccion["bloque"] = ano
        bloques.append(prediccion)
    return pd.concat(bloques)


def auc(prediccion):
    """Probabilidad de puntuar más alto un mes positivo que uno que no lo es."""
    return roc_auc_score(prediccion["y"], prediccion["prob"])


# ---------------------------------------------------------------------------
# Medidas de rentabilidad y riesgo (apartado 3.4.1)
# ---------------------------------------------------------------------------

def sharpe(r):
    """Ratio de Sharpe anual: media entre desviación típica, por la raíz de 12."""
    return r.mean() / r.std() * np.sqrt(12)


def maxima_caida(r):
    """Mayor pérdida acumulada desde un máximo anterior, en porcentaje."""
    valor = (1 + r / 100).cumprod()         # valor de una unidad invertida al principio
    # cummax() es el máximo alcanzado hasta cada mes
    return (valor / valor.cummax() - 1).min() * 100
