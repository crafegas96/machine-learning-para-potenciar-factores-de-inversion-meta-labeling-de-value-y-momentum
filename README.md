# Machine learning para potenciar factores de inversión

**Meta-labeling de value y momentum con variables macroeconómicas**

Código del Trabajo Final de Máster.

Este repositorio contiene solo el código. Los resultados y su explicación están en la memoria. Los datos se descargan con el primer script.

## Cómo ejecutarlo

Con Python 3.12:

```bash
pip install -r requirements.txt
python 01_descargar_datos.py
python 02_preparar_datos.py
python 03_tiempo_real.py
python 04_cribado.py
```

Los scripts se ejecutan en orden. Cada uno muestra sus tablas por pantalla y guarda las figuras en `figuras/`.

## Contenido

| Fichero | Qué hace | Apartados de la memoria |
|---|---|---|
| `config.py` | Fechas y parámetros | todos |
| `funciones.py` | Funciones que usan varios scripts | 3.1, 3.2.1 y 3.4.1 |
| `01_descargar_datos.py` | Descarga los datos de French y de FRED-MD | 3.1.1 |
| `02_preparar_datos.py` | Revisa los datos y prepara las variables (tablas 4.1.1 y 4.1.2, figura 4.1.1) | 3.1, 3.2.1 y 4.1 |
| `03_tiempo_real.py` | Revisa las vintages de FRED-MD y prepara el panel en tiempo real | 3.1.4, 3.1.6 y 4.1.5 |
| `04_cribado.py` | Calcula los compuestos y criba las variables (tablas 4.2.1 a 4.2.3) | 3.2.2 y 4.2 |

## Datos

- [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html): solo publica la última versión de sus ficheros. La memoria usa la de septiembre de 2026, así que una descarga posterior puede dar resultados algo distintos.
- [FRED-MD](https://www.stlouisfed.org/research/economists/mccracken/fred-databases), Reserva Federal de St. Louis: última versión de octubre de 2026 y versiones mensuales desde agosto de 1999.

## Uso de inteligencia artificial

El código se ha revisado con ayuda de IAG.
