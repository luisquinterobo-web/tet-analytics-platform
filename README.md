# TET Analytics

**Plataforma académica para el análisis y la predicción de la Tasa Efectiva de Tributación (TET)
de personas jurídicas colombianas**, construida sobre los archivos Excel de agregados tributarios
de renta y complementarios publicados por la DIAN.

Proyecto del programa de Contaduría Pública — Universidad Católica Luis Amigó.

---

## 1. Qué hace la aplicación

| Etapa | Descripción |
|---|---|
| Carga | Lectura de archivos `.xlsx`, selección de hoja y **detección automática de la fila de encabezado** |
| Detección | Identificación flexible de columnas tributarias por palabras clave normalizadas (sin tildes ni mayúsculas) |
| Limpieza | Conversión numérica, eliminación de nulos, infinitos, duplicados y denominadores no válidos, con **bitácora de filas eliminadas por etapa** |
| Cálculo | `TET = impuesto neto de renta / renta líquida gravable` |
| Exploración | Indicadores, percentiles, histograma y tabla de valores extremos |
| Sectores | Estadísticos de la TET por sector económico y por actividad económica |
| Modelado | Regresión lineal, Ridge, Random Forest, Gradient Boosting y XGBoost con `Pipeline` + `ColumnTransformer` |
| Validación | División 80/20 (`random_state=42`) y validación cruzada de 5 pliegues |
| Interpretación | Frases automáticas sobre desempeño, estabilidad y posible sobreajuste |
| Simulador | TET de una empresa concreta frente a su sector o actividad, con índice de desviación y medidor |
| Territorio | Agrupación por departamento, seccional o región cuando el archivo la incluye |
| Recta | Regresión simple con pendiente interpretada: cómo cambia la TET al variar los ingresos |
| Exportación | Descarga en CSV de datos procesados, resumen sectorial y regional, métricas, predicciones e importancias |

---

## 2. Requisitos

* Python **3.11** o superior
* Windows, macOS o Linux
* Un archivo Excel de agregados DIAN (por ejemplo, *Agregados por sector económico*)

## 3. Instalación

### Windows (PowerShell o CMD)

```bat
cd tet_analytics_project
py -m venv .venv
.venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

### macOS / Linux

```bash
cd tet_analytics_project
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Ejecución

```bat
py -m streamlit run app.py
```

La aplicación abre en `http://localhost:8501`. Cargue el archivo Excel desde la barra lateral.

### Prueba de humo (opcional)

Verifica la cadena completa sin abrir la interfaz:

```bat
py selftest.py "data/Agregados por sector economico.xlsx"
```

---

## 5. Guía de uso

1. **Barra lateral** — cargue el Excel, elija la hoja y confirme la fila de encabezado detectada.
   Ajuste, si lo requiere, el filtro superior de la TET, el porcentaje de prueba y los pliegues de validación.
2. **Sección 2 (Selección de variables)** — revise las columnas detectadas automáticamente.
   Todas son editables: numerador, denominador, sector, actividad y variables independientes.
3. **Pestaña Exploración** — histograma, percentiles, valores extremos y bitácora de limpieza.
4. **Pestaña Sectores** — tabla y gráficos por sector, diagrama de cajas, hallazgos automáticos y
   **detalle de una actividad específica** con buscador (escriba «hotel», «cultivo», «transporte»…).
5. **Pestaña Territorio** — análisis por departamento, seccional o región. Requiere que el archivo
   cargado incluya una columna geográfica (véase la nota más abajo).
6. **Pestaña Simulador** — ingrese ventas, renta líquida gravable e impuesto neto de una empresa y
   compárela con su sector o actividad: diferencia en puntos porcentuales, índice de desviación (z),
   percentil que ocupa, medidor de nivel y equivalencia en pesos de la brecha.
7. **Pestaña Modelos predictivos** — primero la **recta de regresión** (pendiente, ecuación y lectura
   marginal), luego *Entrenar y comparar modelos*; obtendrá la tabla
   `Modelo · MAE · RMSE · R2 · R2_CV · Desviacion_CV`, la dispersión real vs. predicho, el ranking de
   variables y la interpretación automática.
8. **Pestaña Exportación** — descargue los CSV y el pipeline entrenado (`.joblib`).

### Identidad institucional

La aplicación usa los colores de la Universidad Católica Luis Amigó. Para mostrar el logo oficial,
guarde la imagen como **`assets/logo.png`** dentro de la carpeta del proyecto: la aplicación lo detecta
sola al recargar. Mientras no exista ese archivo, muestra un encabezado tipográfico con los colores
institucionales.

### Sobre el análisis territorial

Los *Agregados por sector económico* de la DIAN **no contienen ninguna columna geográfica** — están
organizados por actividad y sector. Para habilitar la pestaña Territorio necesita cargar un archivo
con desagregación territorial (agregados por departamento o por dirección seccional), o un archivo
propio que incluya una columna `departamento`, `region`, `seccional`, `municipio` o `ciudad`. La
detección es automática: no hay que tocar el código.

### Sobre el índice de desviación del simulador

El índice `z` mide cuántas desviaciones estándar separan la TET de la empresa del promedio de su grupo:
hasta 1, dentro del rango sectorial; entre 1 y 2, desviación moderada; por encima de 2, desviación alta.
**No es una calificación de riesgo fiscal de la DIAN ni un indicador de incumplimiento**, y así lo
advierte la propia interfaz: es una medida estadística de distancia respecto del comportamiento
sectorial observado. Una desviación puede obedecer a descuentos tributarios, rentas exentas o pérdidas
compensadas.

### Dos decisiones metodológicas que conviene entender

**a) Exclusión de los componentes de la fórmula.**
La casilla *«Excluir del modelo el numerador y el denominador de la TET»* viene activada por defecto.
Incluir el impuesto neto de renta y la renta líquida gravable como variables predictoras reproduce la
identidad contable `TET = impuesto / renta`: el R² se dispara, pero no mide capacidad predictiva sino
fuga de información. Puede desactivarla para fines demostrativos, y la aplicación lo advierte.

**b) Variables derivadas.**
La casilla *«Agregar variables derivadas»* crea logaritmos y razones sobre ingresos
(`costos/ingresos`, `patrimonio/ingresos`, `deducciones/ingresos`). Las magnitudes monetarias agregadas
son fuertemente asimétricas y, por sí solas, explican muy poco de un cociente; las razones financieras
mejoran de forma apreciable el desempeño sin introducir la identidad contable.

---

## 6. Resultado de referencia

Ejecución sobre *Agregados por sector económico.xlsx* (503 actividades económicas, 89 columnas):

* Registros iniciales: **503** — registros válidos tras depuración: **492**
  (1 fila de totales del archivo fuente, 9 por valores nulos, 1 por renta líquida gravable ≤ 0)
* TET promedio **0.3207** · mediana **0.3321** · mínimo **0.0972** · máximo **0.5880** · desviación **0.0441**
* Sector con mayor TET promedio: *Actividades financieras, inmobiliarias y de seguros* (0.3463)
* Sector con mayor dispersión: *Información y comunicaciones* (σ = 0.0637)

| Modelo | MAE | RMSE | R2 | R2_CV | Desviacion_CV |
|---|---|---|---|---|---|
| Regresión lineal | 0.0298 | 0.0457 | 0.1001 | -2.6770 | 3.8518 |
| Ridge Regression | 0.0298 | 0.0457 | 0.0995 | -1.7366 | 2.6309 |
| Random Forest | 0.0313 | 0.0473 | 0.0365 | -0.0445 | 0.1212 |
| Gradient Boosting | 0.0309 | 0.0483 | -0.0070 | -0.0936 | 0.1904 |
| XGBoost | 0.0338 | 0.0499 | -0.0744 | -0.2087 | 0.2234 |

**Cómo leer esta tabla.** Los R² bajos son un hallazgo sustantivo, no un defecto de la implementación:
en datos agregados por actividad la TET se concentra alrededor de la tarifa nominal (σ = 0.044), de modo
que las magnitudes contables agregadas explican poco de su variación residual. El MAE de ≈ 0.030 equivale
a un error típico de 3.0 puntos porcentuales de TET.

Obsérvese además el contraste entre `R2` y `R2_CV`: los modelos lineales obtienen el mejor R² en la
partición de prueba, pero su R² de validación cruzada es fuertemente negativo y con desviación enorme
(3.85), señal de **inestabilidad entre particiones**. Random Forest, con un R² de prueba menor (0.0365),
es mucho más estable (desviación 0.12). Es exactamente la clase de matiz que la validación cruzada
existe para revelar y que una tabla con solo R² ocultaría. Con datos a nivel de declarante individual
cabe esperar mayor poder explicativo y mayor estabilidad.

---

## 7. Estructura del proyecto

```
tet_analytics_project/
├── app.py                 # Aplicación Streamlit completa
├── selftest.py            # Prueba de humo de la cadena de procesamiento
├── requirements.txt       # Dependencias
├── README.md              # Este archivo
├── .gitignore
├── .streamlit/
│   └── config.toml        # Tema y límite de carga (200 MB)
├── assets/
│   └── capturas/          # Capturas de la aplicación en funcionamiento
├── data/                  # Archivos Excel de entrada
├── docs/
│   ├── METODOLOGIA.md     # Nota metodológica ampliada
│   └── DESPLIEGUE.md      # Guía de publicación en internet
└── models/                # Modelos serializados (.joblib)
```

---

## 8. Publicación en GitHub

```bat
cd tet_analytics_project
git init
git add .
git commit -m "TET Analytics: version inicial"
git branch -M main
git remote add origin https://github.com/USUARIO/tet-analytics.git
git push -u origin main
```

Si el repositorio será público, revise antes que los archivos en `data/` puedan divulgarse.
Los agregados DIAN son información pública; los datos a nivel de declarante **no** deben publicarse.

## 9. Despliegue en Streamlit Community Cloud

**Guía completa paso a paso: [`docs/DESPLIEGUE.md`](docs/DESPLIEGUE.md)** — incluye cómo subir el
proyecto a GitHub desde el navegador, sin instalar Git.

Resumen:

1. Suba el proyecto a un repositorio de GitHub (`app.py` y `requirements.txt` deben quedar en la raíz).
2. Entre a <https://share.streamlit.io> con la cuenta de GitHub.
3. **Create app** → repositorio, rama `main`, archivo principal `app.py`.
4. En *Advanced settings*, elija **Python 3.11**.
5. **Deploy**. La primera construcción tarda entre 3 y 10 minutos.

Para demostraciones, la barra lateral incluye la opción **«Usar un archivo de ejemplo incluido»**, que
carga los agregados DIAN de `data/` sin que el visitante tenga que subir nada.

**Netlify no sirve para esta aplicación**: publica sitios estáticos y no ejecuta un servidor de Python
permanente, que es lo que Streamlit necesita. El detalle está en `docs/DESPLIEGUE.md`.

Notas de despliegue:

* El límite de carga está fijado en 200 MB (`.streamlit/config.toml`).
* `shap` está comentado en `requirements.txt` porque incrementa el tiempo de construcción.
  Descoméntelo solo si necesita el panel de explicabilidad avanzada.
* Para actualizar la aplicación desplegada basta con subir el archivo modificado a GitHub; el
  redespliegue es automático.

## 10. Advertencias metodológicas

* Los modelos son **predictivos, no causales**: describen asociaciones y patrones estadísticos.
* Los resultados dependen de la calidad y representatividad de los datos cargados.
* La TET responde a una **definición operacional** concreta (impuesto neto de renta sobre renta líquida
  gravable); otras definiciones producen valores distintos.
* Un R² bajo o moderado no invalida el análisis.
* Se reportan siempre los tamaños de los conjuntos de entrenamiento, prueba y validación cruzada.
* La aplicación **no ejecuta código** contenido en los archivos cargados: solo lee valores de celdas.

## 11. Licencia y uso

Material académico de uso educativo. Cite la fuente de los datos como
*Dirección de Impuestos y Aduanas Nacionales (DIAN) — Agregados tributarios de renta y complementarios*.
