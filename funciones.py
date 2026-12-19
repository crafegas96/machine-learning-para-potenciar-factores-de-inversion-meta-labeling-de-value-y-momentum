"""Funciones que utilizan varios scripts.

Convenciones: las rentabilidades están en porcentaje, el índice de las tablas es
el mes y la fila del mes t solo contiene información conocida al cierre de t.
"""

import io
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import kurtosis, norm, skew
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    return tabla.join(cargar(f"compuestos_{factor}.csv").shift(1))


def anadir_interacciones(tabla, compuestos):
    """Añade el producto de cada compuesto por la rentabilidad a doce meses."""
    tabla = tabla.copy()
    for v in compuestos:
        tabla[f"{v}_x_ret12"] = tabla[v] * tabla["ret12"]
    return tabla


def entrenar(entrenamiento, variables, modelo):
    """Entrena un modelo: "tasa base", "logistica", "logistica L2" o "gbm"."""
    X, y = entrenamiento[variables], entrenamiento["y"]
    pesos = entrenamiento["peso"] / entrenamiento["peso"].mean()        # media igual a 1
    if modelo == "tasa base":
        # Sin variables: siempre predice la proporción de meses positivos del entrenamiento
        return DummyClassifier().fit(X, y, sample_weight=pesos)
    if modelo == "gbm":
        return GradientBoostingClassifier(**c.GBM).fit(X, y, sample_weight=pesos)
    # StandardScaler deja todas las variables en la misma escala. Guarda la media y la
    # desviación del entrenamiento y usa esas mismas al predecir.
    # Con C infinito la logística no tiene penalización
    C = c.C_L2 if modelo == "logistica L2" else np.inf
    logistica = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
    return logistica.fit(X, y, logisticregression__sample_weight=pesos)


def dividir_en_bloques(tabla, primer_ano=c.PRIMER_BLOQUE, purga=c.PURGA):
    """Da el año inicial, el entrenamiento y la prueba de cada bloque de cinco años."""
    for ano in range(primer_ano, tabla.index[-1].year + 1, c.ANOS_BLOQUE):
        # El entrenamiento crece en cada bloque y deja un mes libre antes de la prueba (purga)
        entrenamiento = tabla[tabla.index < pd.Period(f"{ano}-01") - purga]
        prueba = tabla.loc[str(ano):str(ano + c.ANOS_BLOQUE - 1)]
        yield ano, entrenamiento, prueba


def walk_forward(tabla, variables, modelo, primer_ano=c.PRIMER_BLOQUE, purga=c.PURGA):
    """Predice cada bloque con un modelo entrenado solo con meses anteriores."""
    predicciones = []
    for ano, entrenamiento, prueba in dividir_en_bloques(tabla, primer_ano, purga):
        entrenado = entrenar(entrenamiento, variables, modelo)
        prediccion = prueba[["r", "y", "peso"]].copy()
        # La columna 1 es la probabilidad de que la etiqueta sea 1
        prediccion["prob"] = entrenado.predict_proba(prueba[variables])[:, 1]
        prediccion["bloque"] = ano
        predicciones.append(prediccion)
    return pd.concat(predicciones)


def auc(prediccion):
    """Probabilidad de puntuar más alto un mes positivo que uno que no lo es."""
    return roc_auc_score(prediccion["y"], prediccion["prob"])


def auc_por_bloque(prediccion):
    return pd.Series({bloque: auc(p) for bloque, p in prediccion.groupby("bloque")})


def perdida(prediccion):
    """Log-loss: mide si las probabilidades son correctas. Cuanto menor, mejor."""
    return log_loss(prediccion["y"], prediccion["prob"], labels=[0, 1])


def auc_de_las_sombras(tabla, modelo, variables, desplazadas, primer_ano=c.PRIMER_BLOQUE):
    """AUC de la validación completa con las columnas `desplazadas` movidas k meses."""
    compuestos = [v for v in desplazadas if v != "ret12"]
    resultado = []
    for k in range(c.MIN_DESPLAZAMIENTO, len(tabla) - c.MIN_DESPLAZAMIENTO + 1):
        sombra = tabla.copy()
        sombra[desplazadas] = np.roll(tabla[desplazadas], k, axis=0)
        sombra = anadir_interacciones(sombra, compuestos)
        resultado.append(auc(walk_forward(sombra, variables, modelo, primer_ano)))
    return np.array(resultado)


# ---------------------------------------------------------------------------
# Estrategia: de la probabilidad a la posición (apartado 3.3.8)
# ---------------------------------------------------------------------------

def posicion_umbral(prob):
    """1 (mantener el factor) si la probabilidad es mayor que 0,5 y 0 (salir) si no."""
    return (prob > 0.5).astype(float)


def posicion_escalada(prob):
    """Tamaño de apuesta de López de Prado: cuanto más segura la predicción, más posición."""
    z = (prob - 0.5) / np.sqrt(prob * (1 - prob))       # distancia a 0,5, en desviaciones típicas
    tamano = 2 * norm.cdf(z) - 1                        # pasa esa distancia a un valor de 0 a 1
    return tamano * posicion_umbral(prob)               # cero si la probabilidad no pasa de 0,5


def posicion_volatilidad(r, volatilidad_factor):
    """Referencia: más posición cuando la volatilidad reciente del factor es baja."""
    # Inversa de la volatilidad conocida al cierre del mes anterior
    posicion = (1 / volatilidad_factor.shift(1)).reindex(r.index)
    # Se multiplica por una constante para tener la misma volatilidad que el factor sin filtrar
    return posicion * r.std() / (posicion * r).std()


def costes(posicion):
    """Coste de cada mes: 10 puntos básicos por el cambio de posición."""
    # Antes del primer mes no se tiene el factor: el primer cambio es la posición inicial
    cambio = posicion.diff().abs().fillna(posicion.iloc[0])
    return c.COSTE * cambio


def rentabilidad_neta(r, posicion):
    """Rentabilidad de la estrategia después de costes."""
    return posicion * r - costes(posicion)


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


def estadisticos(r):
    """Estadísticos de los factores: tablas 4.1.1 y 4.7.1. `r` tiene una columna por factor."""
    return pd.DataFrame({
        "Rentabilidad media anual (%)": r.mean() * 12,
        "Volatilidad anual (%)": r.std() * 12 ** 0.5,
        "Ratio de Sharpe anual": sharpe(r),
        "t de la media": r.mean() / (r.std() / len(r) ** 0.5),
        "Asimetría": r.skew(),
        "Curtosis (exceso)": r.kurt(),
        "Peor mes (%)": r.min(),
        "Fecha del peor mes": r.idxmin(),
        "Mejor mes (%)": r.max(),
        "Fecha del mejor mes": r.idxmax(),
        "Meses con rentabilidad positiva (%)": (r > 0).mean() * 100,
        "Máxima caída (%)": maxima_caida(r),
    })


def metricas(neta, posicion):
    """Medidas de una estrategia que aparecen en las tablas 4.5.1, 4.5.2 y 4.7.3."""
    return {
        "Rentabilidad anual (%)": neta.mean() * 12,
        "Volatilidad anual (%)": neta.std() * np.sqrt(12),
        "Sharpe": sharpe(neta),
        "t de la media": neta.mean() / neta.std() * np.sqrt(len(neta)),
        "Máxima caída (%)": maxima_caida(neta),
        "Exposición media": posicion.mean(),
        "Meses fuera": (posicion == 0).sum(),
        "Coste anual (%)": costes(posicion).mean() * 12,
    }


# ---------------------------------------------------------------------------
# Comparación de dos ratios de Sharpe (apartado 3.4.2)
# ---------------------------------------------------------------------------

def retardos(n):
    """Meses de autocorrelación que se tienen en cuenta: regla de Newey y West (1994)."""
    return int(4 * (n / 100) ** (2 / 9))


def aportacion_al_sharpe(r):
    """Lo que aporta cada mes al Sharpe mensual. La media de la serie es el propio Sharpe.

    Un mes suma si su rentabilidad es alta (z) y resta si se aleja mucho de la media (z al
    cuadrado), porque eso aumenta la volatilidad. Sale de derivar media / desviación típica.
    """
    s = r.mean() / r.std(ddof=0)
    z = (r - r.mean()) / r.std(ddof=0)
    return s + z - s / 2 * (z ** 2 - 1)


def ledoit_wolf(a, b):
    """Test de Ledoit y Wolf. Devuelve la diferencia de Sharpe anual (a - b) y su p-valor.

    Se contrasta si la media de la diferencia entre las aportaciones es cero. Una regresión
    solo con constante calcula esa media, y los errores de Newey y West tienen en cuenta la
    autocorrelación y los cambios de volatilidad. Al restar mes a mes, también se tiene en
    cuenta que las dos estrategias están correlacionadas.
    """
    diferencia = (aportacion_al_sharpe(a) - aportacion_al_sharpe(b)).to_numpy()
    modelo = sm.OLS(diferencia, np.ones(len(diferencia))).fit(
        cov_type="HAC", cov_kwds={"maxlags": retardos(len(diferencia))})
    return modelo.params[0] * np.sqrt(12), modelo.pvalues[0]


# ---------------------------------------------------------------------------
# Deflated Sharpe Ratio (apartado 3.4.4)
# ---------------------------------------------------------------------------

def sharpe_maximo_por_azar(varianza, n):
    """Sharpe mensual del mejor de n intentos si ninguno tuviera capacidad (ecuación 3.4.1)."""
    g = np.euler_gamma          # constante de Euler-Mascheroni, 0,5772
    return np.sqrt(varianza) * ((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * np.e)))


def dsr(r, varianza, n):
    """Probabilidad de que el Sharpe verdadero supere el máximo por azar (ecuación 3.4.2).

    `varianza` es la de los Sharpe mensuales de los intentos y `n`, el número de intentos.
    """
    s = r.mean() / r.std()                              # Sharpe mensual
    asimetria, curtosis = skew(r), kurtosis(r, fisher=False)    # una normal tiene curtosis 3
    # El Sharpe se estima peor si hay pérdidas extremas: la asimetría y la curtosis lo corrigen
    error = np.sqrt(1 - asimetria * s + (curtosis - 1) / 4 * s ** 2)
    return norm.cdf((s - sharpe_maximo_por_azar(varianza, n)) * np.sqrt(len(r) - 1) / error)
