"""Paso 2. Revisa y prepara los datos (apartados 3.1, 3.2.1 y 4.1 de la memoria).

Muestra las tablas 4.1.1 y 4.1.2, guarda la figura 4.1.1 y deja en
data/preparados los ficheros que utilizan los scripts siguientes.

Uso: python 02_preparar_datos.py
"""

import matplotlib.pyplot as plt
import pandas as pd

import config as c
import funciones as f

# ---------------------------------------------------------------------------
# 1. Factores de French (apartados 3.1.2 y 3.1.3)
# ---------------------------------------------------------------------------

mensual = f.leer_french("F-F_Research_Data_Factors_CSV.zip")[["Mkt-RF", "HML", "RF"]]
# "inner" se queda con los meses que están en los dos ficheros
mensual = mensual.join(f.leer_french("F-F_Momentum_Factor_CSV.zip"), how="inner")
diario = f.leer_french("F-F_Research_Data_Factors_daily_CSV.zip")[["Mkt-RF", "HML"]]
diario = diario.join(f.leer_french("F-F_Momentum_Factor_daily_CSV.zip"), how="outer")
bm = f.leer_french("6_Portfolios_2x3_CSV.zip", titulo="Value Weight Average of BE/ME")

# Comprobaciones: assert detiene el programa si alguna no se cumple.
# Un registro por mes, sin meses ausentes, valores nulos ni códigos de dato faltante
for tabla in (mensual, bm):
    meses = pd.period_range(tabla.index[0], tabla.index[-1], freq="M")
    assert tabla.index.equals(meses)
    assert not tabla.isna().any().any()
    assert not tabla.isin([-99.99, -999]).any().any()

# Valores extremos: se señalan, pero no se eliminan
print("Valores extremos (a más de diez rangos intercuartílicos de la mediana):")
for factor in ("HML", "Mom"):
    r = mensual[factor]
    rango = r.quantile(0.75) - r.quantile(0.25)
    print(r[(r - r.median()).abs() > 10 * rango].to_string())

# ---------------------------------------------------------------------------
# 2. Variables núcleo (apartado 3.2.1)
# ---------------------------------------------------------------------------

nucleo = f.variables_nucleo(mensual, diario, bm)

# El mayor cambio anual del diferencial debe caer en julio, cuando entran las carteras nuevas
cambio = f.diferencial_valoracion(bm).diff().abs().dropna()
# idxmax() da el mes con el mayor cambio de cada año
mes_mayor_cambio = cambio.groupby(cambio.index.year).idxmax().map(lambda fecha: fecha.month)
print(f"\nMayor cambio del diferencial en julio: {(mes_mayor_cambio == 7).sum()} "
      f"de {len(mes_mayor_cambio)} años")

# ---------------------------------------------------------------------------
# 3. FRED-MD con la última vintage (apartados 3.1.4 y 3.1.6)
# ---------------------------------------------------------------------------

datos, tcodes = f.leer_vintage((c.FRED / "vintages" / f"{c.ULTIMA_VINTAGE}.csv").read_bytes())
fred = f.zscore_expansivo(f.transformar_fred(datos, tcodes))
grupos = f.leer_grupos(fred.columns)

print(f"\nFRED-MD: {fred.shape[1]} series")
print("Series por grupo:", grupos.value_counts().sort_index().to_dict())
print("Con z-score antes de 1970:", fred.loc[:"1969-12"].notna().any().sum())
for mes in ("2020-04", "2025-10"):
    print(f"Series sin dato en {mes}:", datos.loc[mes, fred.columns].isna().sum())

# ---------------------------------------------------------------------------
# 4. Ficheros para los scripts siguientes
# ---------------------------------------------------------------------------

f.guardar(mensual, "factores.csv")
f.guardar(nucleo, "nucleo.csv")
f.guardar(f.normalizar_nucleo(nucleo), "nucleo_z.csv")
f.guardar(fred, "fred_z.csv")

# ---------------------------------------------------------------------------
# 5. Descripción de los factores en el descubrimiento (apartado 4.1.2)
# ---------------------------------------------------------------------------

inicio, fin = c.DESCUBRIMIENTO
r = mensual.loc[inicio:fin, ["HML", "Mom", "Mkt-RF"]]

tabla = pd.DataFrame({
    "Rentabilidad media anual (%)": r.mean() * 12,
    "Volatilidad anual (%)": r.std() * 12 ** 0.5,
    "Ratio de Sharpe anual": f.sharpe(r),
    "t de la media": r.mean() / (r.std() / len(r) ** 0.5),
    "Asimetría": r.skew(),
    "Curtosis (exceso)": r.kurt(),
    "Peor mes (%)": r.min(),
    "Fecha del peor mes": r.idxmin(),
    "Mejor mes (%)": r.max(),
    "Fecha del mejor mes": r.idxmax(),
    "Meses con rentabilidad positiva (%)": (r > 0).mean() * 100,
    "Máxima caída (%)": f.maxima_caida(r),
})
print("\nTabla 4.1.1. Estadísticos de los factores")
print(tabla.round(2).T.to_string())

print("\nCorrelaciones")
print(r.corr().round(2).to_string())

print("\nMeses en los que la etiqueta cambia si se exigen más de 10 puntos básicos")
print(((r > 0) & (r <= 0.10)).sum().to_string())

print("\nSharpe por bloque de prueba")
prueba = r.loc[str(c.PRIMER_BLOQUE):]
bloque = prueba.index.year // c.ANOS_BLOQUE * c.ANOS_BLOQUE      # primer año del bloque
print(prueba.groupby(bloque).apply(f.sharpe).round(2).to_string())

# ---------------------------------------------------------------------------
# 6. Descripción de las variables núcleo (apartado 4.1.3)
# ---------------------------------------------------------------------------

v = nucleo.loc[inicio:fin]
print("\nTabla 4.1.2. Variables núcleo")
print(v.agg(["mean", "std", "min", "max"]).T.round(2).to_string())
print("Meses bajistas:", int(v["bajista"].sum()))

# ---------------------------------------------------------------------------
# 7. Figura 4.1.1
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 4))
for factor in r:
    ax.plot(r.index.to_timestamp(), (1 + r[factor] / 100).cumprod(), label=factor, lw=1.2)
for ano in (1975, 1985, 1995):          # bloques de prueba alternos
    ax.axvspan(pd.Timestamp(f"{ano}-01-01"), pd.Timestamp(f"{ano + 5}-01-01"), color="0.92", zorder=0)
ax.set_yscale("log")
ax.set_ylabel("Riqueza acumulada, base 1 (escala log)")
ax.set_title("Factores en el descubrimiento, 1970–1999 (sombreado: bloques de prueba alternos)")
ax.legend(frameon=False)
fig.tight_layout()
c.FIGURAS.mkdir(exist_ok=True)
fig.savefig(c.FIGURAS / "figura_4.1.1.png", dpi=150)
