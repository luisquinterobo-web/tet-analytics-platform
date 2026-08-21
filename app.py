# -*- coding: utf-8 -*-
"""
TET Analytics
Plataforma académica para el análisis y la predicción de la Tasa Efectiva de
Tributación (TET) de personas jurídicas colombianas, a partir de archivos Excel
con datos agregados de la DIAN.

Ejecución:
    py -m streamlit run app.py

Autor: Proyecto académico - Coordinación de Prácticas, Contaduría Pública.
"""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:  # xgboost es opcional: la aplicación funciona aunque no esté instalado.
    from xgboost import XGBRegressor

    XGBOOST_DISPONIBLE = True
except Exception:  # pragma: no cover - depende del entorno
    XGBRegressor = None  # type: ignore[assignment]
    XGBOOST_DISPONIBLE = False

try:  # SHAP es opcional (explicabilidad avanzada).
    import shap  # type: ignore

    SHAP_DISPONIBLE = True
except Exception:  # pragma: no cover - depende del entorno
    shap = None  # type: ignore[assignment]
    SHAP_DISPONIBLE = False


# ---------------------------------------------------------------------------
# Constantes de configuración
# ---------------------------------------------------------------------------

RANDOM_STATE = 42
EXTENSIONES_VALIDAS = (".xlsx", ".xlsm", ".xltx", ".xls")
TAMANO_MAXIMO_MB = 200
MINIMO_FILAS_ANALISIS = 30
MINIMO_FILAS_MODELADO = 50
MAX_FILAS_ENCABEZADO = 15
CARDINALIDAD_MAXIMA_CATEGORICA = 40
COLUMNA_OBJETIVO = "tet"
ETIQUETA_SIN_DATO = "Sin información"
ETIQUETAS_TOTALES = frozenset(
    {"total", "totales", "subtotal", "subtotales", "gran_total", "total_general", "total_nacional"}
)
LONGITUD_MAXIMA_ETIQUETA = 42

# Identidad institucional de la Universidad Católica Luis Amigó.
# Los tonos de marca se usan en la interfaz; para las marcas de datos se emplea
# una variante ligeramente más saturada del teal institucional, de modo que la
# paleta supere las verificaciones de daltonismo (separación CVD ΔE 20-30,
# cromatismo y banda de luminosidad dentro de rango sobre fondo claro).
COLOR_INSTITUCIONAL = "#00758F"
COLOR_INSTITUCIONAL_NARANJA = "#F5A01D"
COLOR_INSTITUCIONAL_GRIS = "#7F8386"
COLOR_PRIMARIO = "#0086A8"
COLOR_SECUNDARIO = "#E8871A"
COLOR_REFERENCIA = "#6B7280"
PALETA = [COLOR_PRIMARIO, COLOR_SECUNDARIO]

# Paleta de estado, reservada para los niveles de desviación del simulador.
# Nunca se usa para identificar series: cada nivel se acompaña siempre de su
# etiqueta textual, de modo que el significado no depende del color.
COLOR_ESTADO = {
    "Dentro del rango sectorial": "#2E7D4F",
    "Desviación moderada": "#C77700",
    "Desviación alta": "#B3261E",
}

RUTA_PROYECTO = Path(__file__).resolve().parent
NOMBRES_LOGO = ("logo.png", "logo.jpg", "logo.jpeg", "logo.svg", "logo.webp")


def ruta_logo() -> Optional[Path]:
    """Devuelve la ruta del logo institucional si está disponible en assets/."""
    for nombre in NOMBRES_LOGO:
        candidato = RUTA_PROYECTO / "assets" / nombre
        if candidato.exists():
            return candidato
    return None


def formatear_numero(valor: float, decimales: int = 2) -> str:
    """Formatea un número con separadores de miles y decimales al uso colombiano."""
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def acortar_etiqueta(texto: Any, limite: int = LONGITUD_MAXIMA_ETIQUETA) -> str:
    """Recorta etiquetas largas para que no invadan el área del gráfico."""
    valor = str(texto)
    return valor if len(valor) <= limite else valor[: limite - 1].rstrip() + "…"


def _kwargs_ancho() -> Dict[str, Any]:
    """Devuelve el argumento de ancho compatible con la versión de Streamlit.

    Desde Streamlit 1.49 el parámetro ``use_container_width`` fue reemplazado por
    ``width``; se conserva la compatibilidad con versiones anteriores.
    """
    try:
        version = tuple(int(parte) for parte in str(st.__version__).split(".")[:2])
    except Exception:  # pragma: no cover
        version = (0, 0)
    return {"width": "stretch"} if version >= (1, 49) else {"use_container_width": True}


ANCHO: Dict[str, Any] = _kwargs_ancho()


# ---------------------------------------------------------------------------
# Normalización de texto y de nombres de columnas
# ---------------------------------------------------------------------------


def normalizar_texto(valor: Any) -> str:
    """Convierte un texto a minúsculas, sin tildes ni caracteres especiales.

    Los espacios y signos de puntuación se reemplazan por guiones bajos.
    """
    if valor is None:
        return ""
    texto = str(valor).strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(caracter for caracter in texto if not unicodedata.combining(caracter))
    texto = texto.replace("ñ", "n")
    texto = re.sub(r"[^a-z0-9]+", "_", texto)
    texto = re.sub(r"_+", "_", texto).strip("_")
    return texto


def normalizar_columnas(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Normaliza los nombres de columnas evitando colisiones.

    Devuelve el DataFrame renombrado y el mapa {nombre_normalizado: nombre_original}.
    """
    nuevos: List[str] = []
    usados: Dict[str, int] = {}
    mapa: Dict[str, str] = {}

    for posicion, original in enumerate(df.columns):
        base = normalizar_texto(original) or f"columna_{posicion + 1}"
        if base in usados:
            usados[base] += 1
            nombre = f"{base}_{usados[base]}"
        else:
            usados[base] = 0
            nombre = base
        nuevos.append(nombre)
        mapa[nombre] = str(original)

    resultado = df.copy()
    resultado.columns = nuevos
    return resultado, mapa


def detectar_columnas_duplicadas(df: pd.DataFrame) -> List[Tuple[str, str]]:
    """Detecta pares de columnas con contenido idéntico."""
    duplicadas: List[Tuple[str, str]] = []
    columnas = list(df.columns)
    firmas: Dict[str, str] = {}
    for columna in columnas:
        try:
            serie = df[columna]
            firma = pd.util.hash_pandas_object(serie.astype("string"), index=False).sum()
        except Exception:
            continue
        clave = str(firma)
        if clave in firmas:
            duplicadas.append((firmas[clave], columna))
        else:
            firmas[clave] = columna
    return duplicadas


def convertir_a_numerico(serie: pd.Series) -> pd.Series:
    """Convierte una serie a numérico tolerando separadores de miles y símbolos."""
    if pd.api.types.is_numeric_dtype(serie):
        return pd.to_numeric(serie, errors="coerce")

    texto = serie.astype("string").str.strip()
    texto = texto.str.replace(r"[$\s%]", "", regex=True)
    texto = texto.str.replace(r"\((.*)\)", r"-\1", regex=True)  # (123) -> -123
    # Formato colombiano 1.234.567,89 -> 1234567.89
    formato_es = texto.str.contains(r"\d\.\d{3}", regex=True, na=False) | texto.str.contains(",", na=False)
    texto = texto.where(~formato_es, texto.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    texto = texto.str.replace(",", "", regex=False)
    return pd.to_numeric(texto, errors="coerce")


# ---------------------------------------------------------------------------
# Detección flexible de columnas tributarias
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EspecificacionVariable:
    """Reglas de búsqueda por palabras clave para una variable tributaria."""

    clave: str
    etiqueta: str
    tipo: str  # "numerica" | "categorica"
    patrones: Sequence[Tuple[Sequence[str], int]]
    penalizaciones: Sequence[Tuple[str, int]] = field(default_factory=tuple)
    obligatoria: bool = False


ESPECIFICACIONES: Tuple[EspecificacionVariable, ...] = (
    EspecificacionVariable(
        clave="impuesto_neto_de_renta",
        etiqueta="Impuesto neto de renta",
        tipo="numerica",
        obligatoria=True,
        patrones=(
            (("impuesto", "neto", "renta", "con_impuesto_adicionado"), 130),
            (("impuesto", "neto", "renta"), 120),
            (("impuesto", "neto"), 90),
            (("total", "impuesto", "cargo"), 55),
            (("impuesto", "renta"), 40),
        ),
        penalizaciones=(
            ("ganancias_ocasionales", -90),
            ("anticipo", -80),
            ("descuento", -70),
            ("saldo", -70),
            ("sancion", -70),
            ("dividendos", -60),
            ("retencion", -60),
            ("credito", -60),
        ),
    ),
    EspecificacionVariable(
        clave="renta_liquida_gravable",
        etiqueta="Renta líquida gravable",
        tipo="numerica",
        obligatoria=True,
        patrones=(
            (("renta", "liquida", "gravable"), 120),
            (("renta", "liquida"), 70),
            (("base", "gravable"), 50),
        ),
        penalizaciones=(
            ("impuesto", -110),
            ("perdida", -90),
            ("presuntiva", -60),
            ("exenta", -60),
            ("ordinaria", -30),
            ("recuperacion", -60),
        ),
    ),
    EspecificacionVariable(
        clave="ingresos",
        etiqueta="Ingresos",
        tipo="numerica",
        patrones=(
            (("total", "ingresos", "netos"), 120),
            (("ingresos", "brutos", "actividades"), 100),
            (("total", "ingresos"), 85),
            (("ingresos",), 45),
        ),
        penalizaciones=(
            ("no_constitutivos", -90),
            ("ganancias_ocasionales", -90),
            ("devoluciones", -80),
            ("financieros", -50),
            ("otros", -50),
            ("dividendos", -50),
        ),
    ),
    EspecificacionVariable(
        clave="costos",
        etiqueta="Costos",
        tipo="numerica",
        patrones=(
            (("total", "costos", "gastos", "deducibles"), 120),
            (("total", "costos"), 90),
            (("costos",), 60),
        ),
        penalizaciones=(
            ("ganancias_ocasionales", -90),
            ("nomina", -60),
        ),
    ),
    EspecificacionVariable(
        clave="deducciones",
        etiqueta="Deducciones",
        tipo="numerica",
        patrones=(
            (("otros", "gastos", "deducciones"), 120),
            (("deducciones",), 90),
            (("gastos", "administracion"), 55),
            (("deducibles",), 40),
        ),
        penalizaciones=(("recuperacion", -80), ("descuento", -60)),
    ),
    EspecificacionVariable(
        clave="patrimonio",
        etiqueta="Patrimonio",
        tipo="numerica",
        patrones=(
            (("total", "patrimonio", "liquido"), 120),
            (("patrimonio", "liquido"), 105),
            (("total", "patrimonio", "bruto"), 85),
            (("patrimonio",), 60),
        ),
        penalizaciones=(),
    ),
    EspecificacionVariable(
        clave="sector_economico",
        etiqueta="Sector económico",
        tipo="categorica",
        patrones=(
            (("nombre", "sector"), 120),
            (("sector", "economico"), 115),
            (("sector",), 100),
            (("division",), 40),
        ),
        penalizaciones=(("subsector", -60),),
    ),
    EspecificacionVariable(
        clave="region",
        etiqueta="Región o territorio",
        tipo="categorica",
        patrones=(
            (("departamento",), 120),
            (("seccional",), 115),
            (("region",), 110),
            (("territorio",), 100),
            (("municipio",), 90),
            (("ciudad",), 85),
            (("direccion", "seccional"), 95),
        ),
        penalizaciones=(("codigo", -20), ("valor", -50), ("total", -50)),
    ),
    EspecificacionVariable(
        clave="actividad_economica",
        etiqueta="Actividad económica",
        tipo="categorica",
        patrones=(
            (("actividad", "economica"), 120),
            (("actividad",), 100),
            (("ciiu",), 90),
            (("descripcion",), 40),
        ),
        penalizaciones=(("codigo", -20), ("ingresos", -90), ("valor", -50), ("total", -50), ("ordinarias", -60)),
    ),
)

ESPECIFICACIONES_POR_CLAVE: Dict[str, EspecificacionVariable] = {
    especificacion.clave: especificacion for especificacion in ESPECIFICACIONES
}


def _puntuar_columna(nombre: str, especificacion: EspecificacionVariable) -> int:
    """Puntúa qué tan bien un nombre de columna corresponde a una variable."""
    puntaje = -10_000
    for tokens, valor in especificacion.patrones:
        if all(token in nombre for token in tokens):
            puntaje = max(puntaje, valor)
    if puntaje == -10_000:
        return puntaje
    for token, castigo in especificacion.penalizaciones:
        if token in nombre:
            puntaje += castigo
    if nombre == especificacion.clave:
        puntaje += 60
    # A igualdad de coincidencias se prefiere el nombre más corto y directo.
    puntaje -= min(len(nombre) // 12, 4)
    return puntaje


def _resolver_columna_etiqueta(df: pd.DataFrame, columna_codigo: str) -> str:
    """Si una columna categórica es un código numérico, busca su columna de nombre.

    Se acepta una columna de texto como etiqueta cuando existe una
    correspondencia uno a uno con los códigos (misma cardinalidad y un único
    texto por código). Se prefiere la columna de texto más cercana.
    """
    if columna_codigo not in df.columns:
        return columna_codigo
    serie_codigo = df[columna_codigo]
    if not pd.api.types.is_numeric_dtype(serie_codigo):
        return columna_codigo

    codigos_unicos = serie_codigo.nunique(dropna=True)
    if codigos_unicos == 0:
        return columna_codigo

    posicion = list(df.columns).index(columna_codigo)
    candidatas: List[Tuple[int, str]] = []
    for indice, columna in enumerate(df.columns):
        if columna == columna_codigo:
            continue
        serie = df[columna]
        if pd.api.types.is_numeric_dtype(serie):
            continue
        if serie.nunique(dropna=True) != codigos_unicos:
            continue
        try:
            conteo = df[[columna_codigo, columna]].dropna().groupby(columna_codigo, observed=True)[columna].nunique()
        except Exception:
            continue
        if len(conteo) and int(conteo.max()) == 1:
            candidatas.append((abs(indice - posicion), columna))

    if not candidatas:
        return columna_codigo
    candidatas.sort()
    return candidatas[0][1]


def detectar_columnas(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Detecta automáticamente las columnas relevantes del archivo cargado."""
    deteccion: Dict[str, Optional[str]] = {}
    asignadas: set[str] = set()

    for especificacion in ESPECIFICACIONES:
        mejor_columna: Optional[str] = None
        mejor_puntaje = 0
        for columna in df.columns:
            puntaje = _puntuar_columna(str(columna), especificacion)
            if puntaje <= 0:
                continue
            if especificacion.tipo == "numerica":
                convertible = convertir_a_numerico(df[columna].head(200)).notna().mean()
                if convertible < 0.6:
                    puntaje -= 200
            if columna in asignadas:
                puntaje -= 25
            if puntaje > mejor_puntaje:
                mejor_puntaje = puntaje
                mejor_columna = str(columna)

        if mejor_columna and especificacion.tipo == "categorica":
            mejor_columna = _resolver_columna_etiqueta(df, mejor_columna)

        deteccion[especificacion.clave] = mejor_columna
        if mejor_columna:
            asignadas.add(mejor_columna)

    return deteccion


# ---------------------------------------------------------------------------
# Carga de archivos
# ---------------------------------------------------------------------------


def validar_archivo(archivo) -> List[str]:
    """Valida extensión y tamaño del archivo cargado."""
    problemas: List[str] = []
    nombre = getattr(archivo, "name", "") or ""
    if not nombre.lower().endswith(EXTENSIONES_VALIDAS):
        problemas.append(
            f"El archivo '{nombre}' no tiene una extensión válida. Se aceptan: {', '.join(EXTENSIONES_VALIDAS)}."
        )
    tamano = getattr(archivo, "size", None)
    if tamano is not None and tamano > TAMANO_MAXIMO_MB * 1024 * 1024:
        problemas.append(f"El archivo supera el límite de {TAMANO_MAXIMO_MB} MB.")
    return problemas


@st.cache_data(show_spinner=False)
def listar_hojas(contenido: bytes) -> List[str]:
    """Devuelve los nombres de hoja del libro de Excel."""
    with pd.ExcelFile(io.BytesIO(contenido)) as libro:
        return list(libro.sheet_names)


@st.cache_data(show_spinner=False)
def detectar_fila_encabezado(contenido: bytes, hoja: str) -> int:
    """Detecta la fila que contiene los encabezados de la tabla."""
    muestra = pd.read_excel(io.BytesIO(contenido), sheet_name=hoja, header=None, nrows=MAX_FILAS_ENCABEZADO)
    if muestra.empty:
        return 0

    mejor_fila, mejor_puntaje = 0, -1.0
    for indice in range(len(muestra)):
        fila = muestra.iloc[indice]
        no_nulos = fila.notna().sum()
        if no_nulos < 2:
            continue
        textos = [str(valor) for valor in fila.dropna().tolist()]
        proporcion_texto = np.mean([not _es_numero(valor) for valor in textos]) if textos else 0.0
        unicidad = len(set(normalizar_texto(valor) for valor in textos)) / max(len(textos), 1)
        puntaje = float(no_nulos) * (0.5 + proporcion_texto) * (0.5 + unicidad)
        if puntaje > mejor_puntaje:
            mejor_puntaje, mejor_fila = puntaje, indice
    return int(mejor_fila)


def _es_numero(valor: str) -> bool:
    try:
        float(str(valor).replace(",", "").replace("$", "").strip())
        return True
    except (TypeError, ValueError):
        return False


@st.cache_data(show_spinner=False)
def cargar_datos(contenido: bytes, hoja: str, fila_encabezado: int) -> pd.DataFrame:
    """Carga una hoja del Excel usando la fila de encabezado indicada."""
    df = pd.read_excel(io.BytesIO(contenido), sheet_name=hoja, header=fila_encabezado)
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    df.columns = [str(columna) for columna in df.columns]
    return df


# ---------------------------------------------------------------------------
# Limpieza, preparación y cálculo de la TET
# ---------------------------------------------------------------------------


@dataclass
class ResultadoLimpieza:
    """Datos procesados junto con la bitácora de depuración."""

    datos_originales: pd.DataFrame
    datos_procesados: pd.DataFrame
    bitacora: pd.DataFrame
    mapa_columnas: Dict[str, str]
    columnas_duplicadas: List[Tuple[str, str]]
    advertencias: List[str]


def limpiar_y_calcular_tet(
    df_original: pd.DataFrame,
    columna_impuesto: str,
    columna_renta: str,
    columnas_numericas: Sequence[str],
    columnas_categoricas: Sequence[str],
    limite_superior_tet: Optional[float] = 1.0,
    excluir_tet_negativa: bool = True,
) -> ResultadoLimpieza:
    """Limpia el conjunto de datos y calcula la columna ``tet``.

    Documenta el número de filas eliminadas en cada etapa y conserva copia de
    los datos originales y de los procesados.
    """
    advertencias: List[str] = []
    df, mapa_columnas = normalizar_columnas(df_original)
    duplicadas = detectar_columnas_duplicadas(df)

    registros: List[Dict[str, Any]] = []
    filas_previas = len(df)
    registros.append({"Etapa": "Registros iniciales", "Filas_eliminadas": 0, "Filas_restantes": filas_previas})

    def registrar(etapa: str, datos: pd.DataFrame) -> pd.DataFrame:
        nonlocal filas_previas
        eliminadas = filas_previas - len(datos)
        registros.append({"Etapa": etapa, "Filas_eliminadas": int(eliminadas), "Filas_restantes": int(len(datos))})
        filas_previas = len(datos)
        return datos

    # 1. Eliminar filas totalmente vacías y duplicadas.
    df = registrar("Filas completamente vacías", df.dropna(how="all"))
    df = registrar("Filas duplicadas exactas", df.drop_duplicates())

    # 2. Eliminar filas de totales o subtotales del archivo fuente.
    #    Los agregados DIAN incluyen una fila final "Totales" que no es una
    #    observación sectorial y distorsionaría los estadísticos y el modelado.
    mascara_totales = pd.Series(False, index=df.index)
    for columna in df.columns:
        if pd.api.types.is_numeric_dtype(df[columna]):
            continue
        normalizados = df[columna].astype("object").map(normalizar_texto)
        mascara_totales = mascara_totales | normalizados.isin(ETIQUETAS_TOTALES)
    if bool(mascara_totales.any()):
        advertencias.append(
            f"Se detectaron {int(mascara_totales.sum())} fila(s) de totales o subtotales en el archivo fuente; "
            "se excluyeron del análisis por no corresponder a observaciones individuales."
        )
    df = registrar("Filas de totales o subtotales", df[~mascara_totales])

    # 2. Conversión numérica de las columnas de interés.
    columnas_num = [c for c in dict.fromkeys([columna_impuesto, columna_renta, *columnas_numericas]) if c in df.columns]
    for columna in columnas_num:
        convertida = convertir_a_numerico(df[columna])
        perdidos = int(convertida.isna().sum() - df[columna].isna().sum())
        if perdidos > 0:
            advertencias.append(
                f"La columna '{columna}' tenía {perdidos} valores no numéricos que se marcaron como faltantes."
            )
        df[columna] = convertida

    # 3. Limpieza de columnas categóricas.
    for columna in columnas_categoricas:
        if columna in df.columns:
            df[columna] = df[columna].astype("string").str.strip().replace({"": pd.NA})

    # 4. Eliminar infinitos y nulos en las variables de la fórmula.
    df[columnas_num] = df[columnas_num].replace([np.inf, -np.inf], np.nan)
    df = registrar(
        "Nulos en impuesto neto o renta líquida gravable",
        df.dropna(subset=[columna_impuesto, columna_renta]),
    )

    # 5. Excluir denominadores no válidos (renta líquida gravable <= 0).
    df = registrar("Renta líquida gravable menor o igual a cero", df[df[columna_renta] > 0])

    if df.empty:
        vacio = pd.DataFrame(registros)
        return ResultadoLimpieza(df_original, df, vacio, mapa_columnas, duplicadas, advertencias)

    # 6. Cálculo de la TET.
    df[COLUMNA_OBJETIVO] = df[columna_impuesto] / df[columna_renta]
    df[COLUMNA_OBJETIVO] = df[COLUMNA_OBJETIVO].replace([np.inf, -np.inf], np.nan)
    df = registrar("TET no calculable (infinita o nula)", df.dropna(subset=[COLUMNA_OBJETIVO]))

    if excluir_tet_negativa:
        df = registrar("TET negativa", df[df[COLUMNA_OBJETIVO] >= 0])

    if limite_superior_tet is not None:
        df = registrar(
            f"TET superior a {limite_superior_tet:g}",
            df[df[COLUMNA_OBJETIVO] <= limite_superior_tet],
        )

    bitacora = pd.DataFrame(registros)
    return ResultadoLimpieza(df_original, df.reset_index(drop=True), bitacora, mapa_columnas, duplicadas, advertencias)


def agregar_variables_derivadas(
    df: pd.DataFrame,
    columnas_base: Sequence[str],
    columna_ingresos: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Crea razones financieras y transformaciones logarítmicas.

    Las magnitudes monetarias agregadas tienen escalas muy dispares y una
    distribución fuertemente asimétrica; las razones respecto a los ingresos y
    la transformación logarítmica suelen mejorar la capacidad predictiva sin
    introducir la identidad contable de la TET.
    """
    resultado = df.copy()
    nuevas: List[str] = []
    base = [c for c in dict.fromkeys(columnas_base) if c in resultado.columns]

    for columna in base:
        serie = pd.to_numeric(resultado[columna], errors="coerce")
        nombre_log = f"log_{columna}"
        resultado[nombre_log] = np.sign(serie) * np.log1p(np.abs(serie))
        resultado[nombre_log] = resultado[nombre_log].replace([np.inf, -np.inf], np.nan)
        nuevas.append(nombre_log)

    if columna_ingresos and columna_ingresos in resultado.columns:
        ingresos = pd.to_numeric(resultado[columna_ingresos], errors="coerce")
        ingresos_validos = ingresos.where(ingresos > 0)
        for columna in base:
            if columna == columna_ingresos:
                continue
            nombre_razon = f"razon_{columna}_sobre_ingresos"
            serie = pd.to_numeric(resultado[columna], errors="coerce") / ingresos_validos
            resultado[nombre_razon] = serie.replace([np.inf, -np.inf], np.nan)
            nuevas.append(nombre_razon)

    return resultado, nuevas


# ---------------------------------------------------------------------------
# Análisis descriptivo y sectorial
# ---------------------------------------------------------------------------


def resumen_descriptivo(df: pd.DataFrame, registros_iniciales: int) -> Dict[str, float]:
    """Calcula los indicadores descriptivos de la TET."""
    serie = df[COLUMNA_OBJETIVO]
    percentiles = serie.quantile([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    return {
        "registros_iniciales": int(registros_iniciales),
        "registros_validos": int(len(serie)),
        "promedio": float(serie.mean()),
        "mediana": float(serie.median()),
        "minimo": float(serie.min()),
        "maximo": float(serie.max()),
        "desviacion": float(serie.std(ddof=1)) if len(serie) > 1 else 0.0,
        "percentiles": {f"P{int(p * 100)}": float(v) for p, v in percentiles.items()},
    }


def tabla_percentiles(resumen: Dict[str, Any]) -> pd.DataFrame:
    """Convierte el diccionario de percentiles en una tabla."""
    return pd.DataFrame(
        {"Percentil": list(resumen["percentiles"].keys()), "TET": list(resumen["percentiles"].values())}
    )


def analisis_por_grupo(df: pd.DataFrame, columna_grupo: str) -> pd.DataFrame:
    """Resumen estadístico de la TET por sector o actividad económica."""
    if columna_grupo not in df.columns:
        return pd.DataFrame()
    agrupado = (
        df.groupby(columna_grupo, dropna=True, observed=True)[COLUMNA_OBJETIVO]
        .agg(Observaciones="count", TET_promedio="mean", TET_mediana="median", TET_minima="min", TET_maxima="max", Desviacion="std")
        .reset_index()
        .rename(columns={columna_grupo: "Grupo"})
    )
    agrupado["Desviacion"] = agrupado["Desviacion"].fillna(0.0)
    return agrupado.sort_values("TET_promedio", ascending=False).reset_index(drop=True)


def hallazgos_sectoriales(resumen: pd.DataFrame, df: pd.DataFrame, columna_sector: str) -> List[str]:
    """Genera frases interpretativas sobre el comportamiento sectorial."""
    if resumen.empty:
        return []
    mayor = resumen.iloc[0]
    menor = resumen.iloc[-1]
    disperso = resumen.sort_values("Desviacion", ascending=False).iloc[0]
    fila_maxima = df.loc[df[COLUMNA_OBJETIVO].idxmax()]
    sector_maximo = fila_maxima.get(columna_sector, "sin clasificar")
    return [
        f"El sector con mayor TET promedio es **{mayor['Grupo']}** ({mayor['TET_promedio']:.4f}), "
        f"calculado sobre {int(mayor['Observaciones'])} observaciones.",
        f"El sector con menor TET promedio es **{menor['Grupo']}** ({menor['TET_promedio']:.4f}).",
        f"La TET individual más alta de la muestra ({df[COLUMNA_OBJETIVO].max():.4f}) se observa en el sector "
        f"**{sector_maximo}**.",
        f"El sector con mayor dispersión interna es **{disperso['Grupo']}** "
        f"(desviación estándar de {disperso['Desviacion']:.4f}), lo que sugiere heterogeneidad tributaria dentro del sector.",
    ]


# ---------------------------------------------------------------------------
# Modelado predictivo
# ---------------------------------------------------------------------------


def _crear_onehot() -> OneHotEncoder:
    """Crea un OneHotEncoder compatible con distintas versiones de scikit-learn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)  # type: ignore[call-arg]


def construir_preprocesador(columnas_numericas: Sequence[str], columnas_categoricas: Sequence[str]) -> ColumnTransformer:
    """Construye el ColumnTransformer con imputación, escalado y codificación."""
    transformadores = []
    if columnas_numericas:
        transformadores.append(
            (
                "numericas",
                Pipeline(
                    steps=[
                        ("imputacion", SimpleImputer(strategy="median")),
                        ("escalado", StandardScaler()),
                    ]
                ),
                list(columnas_numericas),
            )
        )
    if columnas_categoricas:
        transformadores.append(
            (
                "categoricas",
                Pipeline(
                    steps=[
                        ("imputacion", SimpleImputer(strategy="most_frequent")),
                        ("codificacion", _crear_onehot()),
                    ]
                ),
                list(columnas_categoricas),
            )
        )
    return ColumnTransformer(transformers=transformadores, remainder="drop")


def obtener_modelos() -> Dict[str, Any]:
    """Diccionario de modelos disponibles para el entrenamiento."""
    modelos: Dict[str, Any] = {
        "Regresión lineal": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1, min_samples_leaf=2
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    if XGBOOST_DISPONIBLE:
        modelos["XGBoost"] = XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            objective="reg:squarederror",
        )
    return modelos


def _rmse(y_real: np.ndarray, y_predicho: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_real, y_predicho)))


@dataclass
class ResultadoEntrenamiento:
    """Salida completa del proceso de entrenamiento y validación."""

    metricas: pd.DataFrame
    pipelines: Dict[str, Pipeline]
    predicciones: pd.DataFrame
    n_entrenamiento: int
    n_prueba: int
    columnas_numericas: List[str]
    columnas_categoricas: List[str]
    errores: List[str]
    pliegues: int = 5


def entrenar_modelos(
    df: pd.DataFrame,
    columnas_numericas: Sequence[str],
    columnas_categoricas: Sequence[str],
    modelos_seleccionados: Sequence[str],
    porcentaje_prueba: float = 0.20,
    pliegues: int = 5,
) -> ResultadoEntrenamiento:
    """Entrena, evalúa y valida cruzadamente los modelos seleccionados."""
    columnas_numericas = [c for c in columnas_numericas if c in df.columns]
    columnas_categoricas = [c for c in columnas_categoricas if c in df.columns]
    predictoras = list(columnas_numericas) + list(columnas_categoricas)
    if not predictoras:
        raise ValueError("Debe seleccionar al menos una variable independiente.")

    X = df[predictoras].copy()
    y = df[COLUMNA_OBJETIVO].astype(float)

    # Los valores faltantes en variables categóricas se etiquetan de forma
    # explícita. Dejarlos como nulos generaría una categoría espuria "None" en la
    # codificación one-hot, porque el imputador no reconoce ``None`` en columnas
    # de tipo objeto como valor faltante.
    for columna in columnas_categoricas:
        serie = X[columna].astype("object")
        X[columna] = serie.where(pd.notna(serie), ETIQUETA_SIN_DATO).astype(str)

    X_entrena, X_prueba, y_entrena, y_prueba = train_test_split(
        X, y, test_size=porcentaje_prueba, random_state=RANDOM_STATE
    )

    disponibles = obtener_modelos()
    filas: List[Dict[str, Any]] = []
    pipelines: Dict[str, Pipeline] = {}
    predicciones = pd.DataFrame({"TET_real": y_prueba.to_numpy()}, index=y_prueba.index)
    errores: List[str] = []
    kfold = KFold(n_splits=max(2, min(pliegues, len(X_entrena) // 2)), shuffle=True, random_state=RANDOM_STATE)

    for nombre in modelos_seleccionados:
        if nombre not in disponibles:
            continue
        pipeline = Pipeline(
            steps=[
                ("preprocesamiento", construir_preprocesador(columnas_numericas, columnas_categoricas)),
                ("modelo", disponibles[nombre]),
            ]
        )
        try:
            pipeline.fit(X_entrena, y_entrena)
            pred_prueba = pipeline.predict(X_prueba)
            pred_entrena = pipeline.predict(X_entrena)
            puntajes_cv = cross_val_score(pipeline, X_entrena, y_entrena, cv=kfold, scoring="r2", n_jobs=1)
        except Exception as error:  # pragma: no cover - depende de los datos
            errores.append(f"El modelo '{nombre}' no pudo entrenarse: {error}")
            continue

        filas.append(
            {
                "Modelo": nombre,
                "MAE": float(mean_absolute_error(y_prueba, pred_prueba)),
                "RMSE": _rmse(y_prueba.to_numpy(), pred_prueba),
                "R2": float(r2_score(y_prueba, pred_prueba)),
                "R2_CV": float(np.mean(puntajes_cv)),
                "Desviacion_CV": float(np.std(puntajes_cv)),
                "R2_entrenamiento": float(r2_score(y_entrena, pred_entrena)),
            }
        )
        pipelines[nombre] = pipeline
        predicciones[f"Prediccion_{nombre}"] = pred_prueba

    metricas = pd.DataFrame(filas)
    if not metricas.empty:
        metricas = metricas.sort_values(["R2", "MAE"], ascending=[False, True]).reset_index(drop=True)
        metricas.insert(0, "Ranking", np.arange(1, len(metricas) + 1))

    return ResultadoEntrenamiento(
        metricas=metricas,
        pipelines=pipelines,
        predicciones=predicciones.reset_index(drop=True),
        n_entrenamiento=int(len(X_entrena)),
        n_prueba=int(len(X_prueba)),
        columnas_numericas=list(columnas_numericas),
        columnas_categoricas=list(columnas_categoricas),
        errores=errores,
        pliegues=int(kfold.get_n_splits()),
    )


def nombres_de_caracteristicas(pipeline: Pipeline) -> List[str]:
    """Obtiene los nombres de las variables después del preprocesamiento."""
    preprocesador = pipeline.named_steps["preprocesamiento"]
    try:
        return [str(nombre) for nombre in preprocesador.get_feature_names_out()]
    except Exception:  # pragma: no cover - versiones antiguas
        return [f"variable_{indice}" for indice in range(len(getattr(preprocesador, "transformers_", [])))]


def importancia_variables(pipeline: Pipeline) -> pd.DataFrame:
    """Extrae la importancia de variables del modelo entrenado."""
    modelo = pipeline.named_steps["modelo"]
    nombres = nombres_de_caracteristicas(pipeline)

    if hasattr(modelo, "feature_importances_"):
        valores = np.asarray(modelo.feature_importances_, dtype=float)
        etiqueta = "Importancia"
    elif hasattr(modelo, "coef_"):
        valores = np.abs(np.asarray(modelo.coef_, dtype=float)).ravel()
        etiqueta = "Coeficiente absoluto"
    else:
        return pd.DataFrame()

    longitud = min(len(nombres), len(valores))
    tabla = pd.DataFrame({"Variable": nombres[:longitud], etiqueta: valores[:longitud]})
    tabla = tabla.sort_values(etiqueta, ascending=False).reset_index(drop=True)
    tabla.insert(0, "Ranking", np.arange(1, len(tabla) + 1))
    return tabla


def interpretaciones_automaticas(resultado: ResultadoEntrenamiento) -> List[str]:
    """Redacta interpretaciones automáticas de los resultados del modelado."""
    frases: List[str] = []
    metricas = resultado.metricas
    if metricas.empty:
        return ["No hay resultados de modelado disponibles para interpretar."]

    mejor = metricas.iloc[0]
    menor_mae = metricas.sort_values("MAE").iloc[0]
    r2 = float(mejor["R2"])

    if mejor["Modelo"] == menor_mae["Modelo"]:
        frases.append(
            f"{mejor['Modelo']} presentó el mayor R² ({r2:.4f}) y el menor MAE ({mejor['MAE']:.4f}), "
            "por lo que fue el modelo con mejor desempeño predictivo en esta muestra."
        )
    else:
        frases.append(
            f"{mejor['Modelo']} presentó el mayor R² ({r2:.4f}), mientras que {menor_mae['Modelo']} "
            f"obtuvo el menor MAE ({menor_mae['MAE']:.4f}); la elección final depende del criterio de error priorizado."
        )

    frases.append(
        f"Un R² de {r2:.4f} indica que el modelo explica aproximadamente el {r2 * 100:.2f}% de la variabilidad "
        "observada en la TET dentro del conjunto de prueba."
    )
    frases.append(
        f"El error absoluto medio de {mejor['MAE']:.4f} equivale a una desviación típica de "
        f"{mejor['MAE'] * 100:.2f} puntos porcentuales respecto de la TET observada."
    )
    frases.append(
        f"La validación cruzada de {resultado.pliegues} pliegues arrojó un R² promedio de "
        f"{float(mejor['R2_CV']):.4f} con una desviación estándar de {float(mejor['Desviacion_CV']):.4f}, "
        "lo que permite valorar la estabilidad del desempeño entre particiones."
    )

    brecha = float(mejor["R2_entrenamiento"]) - r2
    if brecha > 0.20:
        frases.append(
            f"Advertencia: la diferencia entre el R² de entrenamiento ({float(mejor['R2_entrenamiento']):.4f}) y el de "
            f"prueba ({r2:.4f}) es de {brecha:.4f}, lo que sugiere un posible sobreajuste del modelo."
        )
    else:
        frases.append(
            f"La diferencia entre el R² de entrenamiento ({float(mejor['R2_entrenamiento']):.4f}) y el de prueba "
            f"({r2:.4f}) es de {brecha:.4f}, sin evidencia marcada de sobreajuste."
        )

    if r2 < 0.3:
        frases.append(
            "Un R² bajo o moderado no invalida el análisis: indica que las variables disponibles capturan solo una "
            "parte de la variabilidad de la TET y que existen factores no observados en los datos agregados."
        )

    frases.append(
        f"Los resultados se estimaron con {resultado.n_entrenamiento} observaciones de entrenamiento y "
        f"{resultado.n_prueba} de prueba. Se trata de relaciones de asociación y capacidad predictiva, no de "
        "relaciones causales."
    )
    return frases


# ---------------------------------------------------------------------------
# Utilidades de exportación
# ---------------------------------------------------------------------------


def a_csv(df: pd.DataFrame) -> bytes:
    """Serializa un DataFrame a CSV UTF-8 con BOM (compatible con Excel en Windows)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def boton_descarga(etiqueta: str, df: pd.DataFrame, nombre_archivo: str, clave: str) -> None:
    """Muestra un botón de descarga si el DataFrame tiene contenido."""
    if df is None or df.empty:
        st.caption(f"{etiqueta}: sin datos disponibles.")
        return
    st.download_button(
        label=etiqueta,
        data=a_csv(df),
        file_name=nombre_archivo,
        mime="text/csv",
        key=clave,
        **ANCHO,
    )


# ---------------------------------------------------------------------------
# Interfaz: barra lateral
# ---------------------------------------------------------------------------


def render_barra_lateral() -> Dict[str, Any]:
    """Construye la barra lateral y devuelve la configuración seleccionada."""
    st.sidebar.header("Configuración")
    archivo = st.sidebar.file_uploader(
        "Archivo Excel con datos DIAN",
        type=[extension.lstrip(".") for extension in EXTENSIONES_VALIDAS],
        help="Agregados tributarios de renta y complementarios (personas jurídicas).",
    )

    configuracion: Dict[str, Any] = {"archivo": archivo}
    ejemplos = sorted((RUTA_PROYECTO / "data").glob("*.xlsx")) if (RUTA_PROYECTO / "data").exists() else []

    if archivo is None:
        if not ejemplos:
            st.sidebar.info("Cargue un archivo para habilitar el análisis.")
            return configuracion
        usar_ejemplo = st.sidebar.checkbox(
            "Usar un archivo de ejemplo incluido",
            value=False,
            help="Permite explorar la aplicación sin cargar datos propios, por ejemplo en una demostración.",
        )
        if not usar_ejemplo:
            st.sidebar.info("Cargue un archivo para habilitar el análisis.")
            return configuracion
        nombre_ejemplo = st.sidebar.selectbox("Archivo de ejemplo", [ruta.name for ruta in ejemplos])
        try:
            contenido = (RUTA_PROYECTO / "data" / nombre_ejemplo).read_bytes()
        except OSError as error:
            st.sidebar.error(f"No fue posible leer el archivo de ejemplo: {error}")
            return configuracion
        configuracion["archivo"] = nombre_ejemplo
        st.sidebar.caption(f"Trabajando con el archivo de ejemplo «{nombre_ejemplo}».")
    else:
        problemas = validar_archivo(archivo)
        if problemas:
            for problema in problemas:
                st.sidebar.error(problema)
            configuracion["archivo"] = None
            return configuracion
        contenido = archivo.getvalue()

    configuracion["contenido"] = contenido

    try:
        hojas = listar_hojas(contenido)
    except Exception as error:
        st.sidebar.error(f"No fue posible leer el libro de Excel: {error}")
        configuracion["archivo"] = None
        return configuracion

    hoja = st.sidebar.selectbox("Hoja del libro", hojas, index=0)
    configuracion["hoja"] = hoja

    try:
        fila_sugerida = detectar_fila_encabezado(contenido, hoja)
    except Exception:
        fila_sugerida = 0

    automatico = st.sidebar.checkbox(
        "Detección automática de encabezados", value=True, help=f"Fila sugerida: {fila_sugerida + 1}."
    )
    if automatico:
        fila_encabezado = fila_sugerida
        st.sidebar.caption(f"Encabezado detectado en la fila {fila_encabezado + 1} de la hoja.")
    else:
        fila_encabezado = st.sidebar.number_input(
            "Fila de encabezado (1 = primera fila)", min_value=1, max_value=100, value=fila_sugerida + 1, step=1
        ) - 1
    configuracion["fila_encabezado"] = int(fila_encabezado)

    st.sidebar.subheader("Fórmula de la TET")
    st.sidebar.latex(r"TET = \frac{I_{neto}}{RLG}")
    st.sidebar.markdown(
        "$I_{neto}$ = impuesto neto de renta  \n$RLG$ = renta líquida gravable",
        unsafe_allow_html=False,
    )
    st.sidebar.caption(
        "Se excluyen observaciones con renta líquida gravable menor o igual a cero, valores nulos e infinitos."
    )

    configuracion["excluir_negativas"] = st.sidebar.checkbox("Excluir TET negativas", value=True)
    aplicar_limite = st.sidebar.checkbox("Acotar TET superiormente", value=True)
    configuracion["limite_superior"] = (
        st.sidebar.slider("Límite superior de la TET", 0.1, 5.0, 1.0, 0.05) if aplicar_limite else None
    )

    st.sidebar.subheader("Entrenamiento")
    configuracion["porcentaje_prueba"] = (
        st.sidebar.slider("Porcentaje del conjunto de prueba (%)", 10, 40, 20, 5) / 100.0
    )
    configuracion["pliegues"] = st.sidebar.slider("Pliegues de validación cruzada", 3, 10, 5, 1)
    st.sidebar.caption(f"Semilla fija: random_state = {RANDOM_STATE}")

    return configuracion


# ---------------------------------------------------------------------------
# Interfaz: secciones y pestañas
# ---------------------------------------------------------------------------


def seccion_carga(configuracion: Dict[str, Any]) -> Optional[pd.DataFrame]:
    """Sección 1: carga y validación de datos."""
    st.subheader("1. Carga y validación de datos")
    try:
        df = cargar_datos(configuracion["contenido"], configuracion["hoja"], configuracion["fila_encabezado"])
    except Exception as error:
        st.error(f"No fue posible leer la hoja seleccionada: {error}")
        return None

    if df.empty or df.shape[1] < 2:
        st.error(
            "La hoja seleccionada no contiene una tabla utilizable. Verifique la hoja o ajuste la fila de encabezado."
        )
        return None

    columna_uno, columna_dos, columna_tres = st.columns(3)
    columna_uno.metric("Filas leídas", f"{len(df):,}".replace(",", "."))
    columna_dos.metric("Columnas leídas", df.shape[1])
    columna_tres.metric("Hoja", configuracion["hoja"])

    if len(df) < MINIMO_FILAS_ANALISIS:
        st.warning(
            f"El conjunto tiene solo {len(df)} filas. Con menos de {MINIMO_FILAS_ANALISIS} registros los resultados "
            "estadísticos son poco confiables."
        )

    with st.expander("Vista previa de los datos originales"):
        st.dataframe(df.head(20), **ANCHO)

    return df


def seccion_variables(df_normalizado: pd.DataFrame, deteccion: Dict[str, Optional[str]]) -> Optional[Dict[str, Any]]:
    """Sección 2: selección de variables tributarias."""
    st.subheader("2. Selección de variables tributarias")
    st.caption(
        "La detección automática se basa en palabras clave normalizadas (sin tildes ni mayúsculas). "
        "Puede corregir cualquier asignación manualmente."
    )

    columnas = list(df_normalizado.columns)
    numericas_posibles = [
        c for c in columnas if convertir_a_numerico(df_normalizado[c].head(200)).notna().mean() >= 0.6
    ]
    categoricas_posibles = [c for c in columnas if c not in numericas_posibles]

    def indice_de(clave: str, opciones: List[str]) -> int:
        detectada = deteccion.get(clave)
        return opciones.index(detectada) + 1 if detectada in opciones else 0

    izquierda, derecha = st.columns(2)
    with izquierda:
        columna_impuesto = st.selectbox(
            "Impuesto neto de renta (numerador)",
            options=["— seleccione —"] + numericas_posibles,
            index=indice_de("impuesto_neto_de_renta", numericas_posibles),
        )
        columna_renta = st.selectbox(
            "Renta líquida gravable (denominador)",
            options=["— seleccione —"] + numericas_posibles,
            index=indice_de("renta_liquida_gravable", numericas_posibles),
        )
    with derecha:
        columna_sector = st.selectbox(
            "Sector económico",
            options=["— sin sector —"] + categoricas_posibles + numericas_posibles,
            index=indice_de("sector_economico", categoricas_posibles + numericas_posibles),
        )
        columna_actividad = st.selectbox(
            "Actividad económica",
            options=["— sin actividad —"] + categoricas_posibles + numericas_posibles,
            index=indice_de("actividad_economica", categoricas_posibles + numericas_posibles),
        )
        columna_region = st.selectbox(
            "Región o territorio (departamento, seccional)",
            options=["— sin región —"] + categoricas_posibles + numericas_posibles,
            index=indice_de("region", categoricas_posibles + numericas_posibles),
            help=(
                "Solo está disponible si el archivo cargado incluye una columna geográfica. "
                "Los agregados por sector económico de la DIAN no la traen."
            ),
        )

    if columna_impuesto.startswith("—") or columna_renta.startswith("—"):
        st.error(
            "Debe indicar las columnas de impuesto neto de renta y renta líquida gravable para calcular la TET."
        )
        return None
    if columna_impuesto == columna_renta:
        st.error("El numerador y el denominador de la TET no pueden ser la misma columna.")
        return None

    componentes = [columna_impuesto, columna_renta]
    predeterminadas = [
        deteccion.get(clave)
        for clave in ("ingresos", "costos", "deducciones", "patrimonio")
        if deteccion.get(clave) in numericas_posibles
    ]

    excluir_componentes = st.checkbox(
        "Excluir del modelo el numerador y el denominador de la TET (recomendado)",
        value=True,
        help=(
            "La TET es por definición el cociente entre ambas variables. Incluirlas como predictoras genera "
            "una identidad contable (fuga de información) y sobreestima el desempeño del modelo."
        ),
    )

    opciones_numericas = [c for c in numericas_posibles if c != COLUMNA_OBJETIVO]
    if excluir_componentes:
        opciones_predeterminadas = [c for c in predeterminadas if c not in componentes]
    else:
        opciones_predeterminadas = list(dict.fromkeys(predeterminadas + componentes))

    variables_numericas = st.multiselect(
        "Variables independientes numéricas",
        options=opciones_numericas,
        default=[c for c in opciones_predeterminadas if c in opciones_numericas],
    )

    opciones_categoricas: List[str] = []
    for candidata in (columna_sector, columna_actividad):
        if not candidata.startswith("—") and candidata in df_normalizado.columns:
            opciones_categoricas.append(candidata)
    opciones_categoricas.extend(
        [c for c in categoricas_posibles if c not in opciones_categoricas]
    )

    categoricas_seguras = [
        c
        for c in opciones_categoricas[:2]
        if df_normalizado[c].nunique(dropna=True) <= CARDINALIDAD_MAXIMA_CATEGORICA
    ]
    variables_categoricas = st.multiselect(
        "Variables independientes categóricas",
        options=opciones_categoricas,
        default=categoricas_seguras,
        help=(
            "Las variables con muchas categorías distintas (por ejemplo, la actividad económica cuando cada fila "
            "es una actividad única) generan cientos de columnas al codificarse y provocan sobreajuste."
        ),
    )

    for columna in variables_categoricas:
        cardinalidad = df_normalizado[columna].nunique(dropna=True)
        if cardinalidad > CARDINALIDAD_MAXIMA_CATEGORICA:
            st.warning(
                f"La variable '{columna}' tiene {cardinalidad} categorías distintas. Su codificación one-hot puede "
                "provocar sobreajuste y resultados poco generalizables."
            )

    usar_derivadas = st.checkbox(
        "Agregar variables derivadas (logaritmos y razones sobre ingresos)",
        value=True,
        help=(
            "Las magnitudes monetarias agregadas son muy asimétricas. Las razones financieras "
            "(costos/ingresos, patrimonio/ingresos, etc.) y los logaritmos suelen mejorar sustancialmente "
            "la capacidad predictiva de los modelos sin introducir la identidad contable de la TET."
        ),
    )

    if not excluir_componentes and any(c in variables_numericas for c in componentes):
        st.warning(
            "Está incluyendo el numerador y/o el denominador de la TET como variables predictoras. El R² resultante "
            "reflejará una identidad contable y no una capacidad predictiva real."
        )

    return {
        "columna_impuesto": columna_impuesto,
        "columna_renta": columna_renta,
        "columna_sector": None if columna_sector.startswith("—") else columna_sector,
        "columna_actividad": None if columna_actividad.startswith("—") else columna_actividad,
        "columna_region": None if columna_region.startswith("—") else columna_region,
        "variables_numericas": variables_numericas,
        "variables_categoricas": variables_categoricas,
        "usar_derivadas": usar_derivadas,
        "excluir_componentes": excluir_componentes,
        "columna_ingresos": deteccion.get("ingresos"),
    }


def seccion_indicadores(resumen: Dict[str, Any]) -> None:
    """Sección 3: indicadores principales."""
    st.subheader("3. Indicadores principales")
    fila_uno = st.columns(4)
    fila_uno[0].metric("Registros iniciales", f"{resumen['registros_iniciales']:,}".replace(",", "."))
    fila_uno[1].metric("Registros válidos", f"{resumen['registros_validos']:,}".replace(",", "."))
    fila_uno[2].metric("TET promedio", f"{resumen['promedio']:.4f}")
    fila_uno[3].metric("TET mediana", f"{resumen['mediana']:.4f}")

    fila_dos = st.columns(4)
    fila_dos[0].metric("TET mínima", f"{resumen['minimo']:.4f}")
    fila_dos[1].metric("TET máxima", f"{resumen['maximo']:.4f}")
    fila_dos[2].metric("Desviación estándar", f"{resumen['desviacion']:.4f}")
    retencion = (
        resumen["registros_validos"] / resumen["registros_iniciales"] * 100 if resumen["registros_iniciales"] else 0.0
    )
    fila_dos[3].metric("Registros conservados", f"{retencion:.1f}%")


def pestana_exploracion(df: pd.DataFrame, resumen: Dict[str, Any], limpieza: ResultadoLimpieza) -> None:
    """Pestaña de exploración descriptiva."""
    st.markdown("### Distribución de la Tasa Efectiva de Tributación")

    izquierda, derecha = st.columns([2, 1])
    with izquierda:
        figura = px.histogram(
            df,
            x=COLUMNA_OBJETIVO,
            nbins=40,
            title="Histograma de la TET",
            labels={COLUMNA_OBJETIVO: "TET"},
            color_discrete_sequence=[COLOR_PRIMARIO],
        )
        figura.add_vline(
            x=resumen["promedio"],
            line_dash="dash",
            line_color=COLOR_SECUNDARIO,
            annotation_text=f"Promedio {resumen['promedio']:.3f}",
            annotation_position="top left",
            annotation_font_color=COLOR_SECUNDARIO,
        )
        figura.add_vline(
            x=resumen["mediana"],
            line_dash="dot",
            line_color=COLOR_REFERENCIA,
            annotation_text=f"Mediana {resumen['mediana']:.3f}",
            annotation_position="top right",
            annotation_font_color=COLOR_REFERENCIA,
        )
        figura.update_layout(bargap=0.05, yaxis_title="Frecuencia", plot_bgcolor="white")
        figura.update_xaxes(showgrid=False)
        figura.update_yaxes(gridcolor="#E8EAED")
        st.plotly_chart(figura, **ANCHO)
    with derecha:
        st.markdown("**Percentiles de la TET**")
        st.dataframe(tabla_percentiles(resumen), **ANCHO, hide_index=True)

    st.markdown("### Valores extremos")
    cantidad = st.slider("Número de registros extremos a mostrar", 5, 30, 10, 1, key="extremos")
    columnas_vista = [
        columna
        for columna in [
            limpieza.datos_procesados.columns[0],
            COLUMNA_OBJETIVO,
        ]
        if columna in df.columns
    ]
    columnas_vista = list(dict.fromkeys(columnas_vista + [COLUMNA_OBJETIVO]))
    superior, inferior = st.columns(2)
    with superior:
        st.markdown("**TET más altas**")
        st.dataframe(df.nlargest(cantidad, COLUMNA_OBJETIVO)[columnas_vista], **ANCHO)
    with inferior:
        st.markdown("**TET más bajas**")
        st.dataframe(df.nsmallest(cantidad, COLUMNA_OBJETIVO)[columnas_vista], **ANCHO)

    st.markdown("### Bitácora de limpieza")
    st.dataframe(limpieza.bitacora, **ANCHO, hide_index=True)
    if limpieza.columnas_duplicadas:
        st.info(
            "Columnas con contenido idéntico detectadas: "
            + "; ".join(f"{a} = {b}" for a, b in limpieza.columnas_duplicadas[:10])
        )
    for advertencia in limpieza.advertencias[:10]:
        st.caption(f"• {advertencia}")


def pestana_sectores(df: pd.DataFrame, seleccion: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pestaña de análisis sectorial y por actividad."""
    columna_sector = seleccion.get("columna_sector")
    columna_actividad = seleccion.get("columna_actividad")

    resumen_sector = analisis_por_grupo(df, columna_sector) if columna_sector else pd.DataFrame()
    resumen_actividad = analisis_por_grupo(df, columna_actividad) if columna_actividad else pd.DataFrame()

    if resumen_sector.empty:
        st.info("No se seleccionó una columna de sector económico, por lo que no hay análisis sectorial disponible.")
    else:
        st.markdown("### 5. Análisis por sector económico")
        st.dataframe(resumen_sector, **ANCHO, hide_index=True)

        # Gráfico de puntos: las medias sectoriales difieren en centésimas, de modo
        # que un gráfico de barras desde cero las haría ver idénticas. Un punto no
        # codifica longitud, por lo que admite un eje ajustado al rango real.
        grafico = resumen_sector.sort_values("TET_promedio").copy()
        grafico["Etiqueta"] = grafico["Grupo"].map(acortar_etiqueta)
        promedio_general = float(df[COLUMNA_OBJETIVO].mean())

        figura = px.scatter(
            grafico,
            x="TET_promedio",
            y="Etiqueta",
            title="TET promedio por sector económico",
            labels={"TET_promedio": "TET promedio", "Etiqueta": ""},
            custom_data=["Grupo", "Observaciones", "TET_mediana", "Desviacion"],
            color_discrete_sequence=[COLOR_PRIMARIO],
        )
        figura.update_traces(
            marker={"size": 13, "line": {"width": 2, "color": "white"}},
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>TET promedio: %{x:.4f}"
                "<br>Mediana: %{customdata[2]:.4f}<br>Desviación: %{customdata[3]:.4f}"
                "<br>Observaciones: %{customdata[1]}<extra></extra>"
            ),
        )
        figura.add_vline(
            x=promedio_general,
            line_dash="dot",
            line_color=COLOR_REFERENCIA,
            annotation_text=f"Promedio general {promedio_general:.4f}",
            annotation_position="top",
            annotation_font_color=COLOR_REFERENCIA,
        )
        figura.update_layout(
            height=max(380, 34 * len(grafico)),
            plot_bgcolor="white",
            margin={"l": 10, "r": 30, "t": 60, "b": 40},
        )
        figura.update_xaxes(gridcolor="#E8EAED", tickformat=".3f")
        figura.update_yaxes(showgrid=False)
        st.plotly_chart(figura, **ANCHO)
        st.caption(
            "El eje horizontal está ajustado al rango observado; las diferencias entre sectores son de "
            "centésimas. La línea punteada marca el promedio general de la muestra."
        )

        # Diagrama de cajas horizontal: los nombres sectoriales son largos y en
        # orientación vertical resultarían ilegibles.
        datos_caja = df[[columna_sector, COLUMNA_OBJETIVO]].dropna().copy()
        datos_caja["Sector"] = datos_caja[columna_sector].map(acortar_etiqueta)
        orden = (
            datos_caja.groupby("Sector", observed=True)[COLUMNA_OBJETIVO].median().sort_values().index.tolist()
        )
        caja = px.box(
            datos_caja,
            x=COLUMNA_OBJETIVO,
            y="Sector",
            orientation="h",
            title="Dispersión de la TET dentro de cada sector",
            labels={COLUMNA_OBJETIVO: "TET", "Sector": ""},
            color_discrete_sequence=[COLOR_PRIMARIO],
            points="outliers",
        )
        caja.update_layout(
            height=max(420, 42 * len(orden)),
            plot_bgcolor="white",
            yaxis={"categoryorder": "array", "categoryarray": orden},
            margin={"l": 10, "r": 30, "t": 60, "b": 40},
        )
        caja.update_xaxes(gridcolor="#E8EAED")
        caja.update_yaxes(showgrid=False)
        st.plotly_chart(caja, **ANCHO)

        for frase in hallazgos_sectoriales(resumen_sector, df, columna_sector):
            st.markdown(f"- {frase}")

    if not resumen_actividad.empty:
        st.markdown("### Análisis por actividad económica")
        cantidad = st.slider("Actividades a mostrar", 5, 40, 15, 5, key="actividades")
        st.dataframe(resumen_actividad.head(cantidad), **ANCHO, hide_index=True)

        st.markdown("#### Detalle de una actividad específica")
        st.caption(
            "Seleccione una actividad — por ejemplo, la hotelera — para ver sus estadísticos y su posición "
            "frente al sector al que pertenece."
        )
        actividades = resumen_actividad["Grupo"].astype(str).tolist()
        busqueda = st.text_input(
            "Filtrar actividades por palabra clave", value="", key="busqueda_actividad",
            placeholder="hotel, alojamiento, cultivo, transporte…",
        )
        if busqueda.strip():
            patron = normalizar_texto(busqueda)
            filtradas = [a for a in actividades if patron in normalizar_texto(a)]
        else:
            filtradas = actividades

        if not filtradas:
            st.info(f"Ninguna actividad coincide con «{busqueda}».")
        else:
            actividad = st.selectbox("Actividad económica", filtradas, key="detalle_actividad")
            fila = resumen_actividad[resumen_actividad["Grupo"].astype(str) == actividad].iloc[0]
            observaciones_actividad = df[df[columna_actividad].astype(str) == actividad]

            tarjetas = st.columns(4)
            tarjetas[0].metric("TET promedio", f"{fila['TET_promedio']:.4f}")
            tarjetas[1].metric("TET mediana", f"{fila['TET_mediana']:.4f}")
            tarjetas[2].metric("Desviación", f"{fila['Desviacion']:.4f}")
            tarjetas[3].metric("Observaciones", int(fila["Observaciones"]))

            posicion = int(resumen_actividad.index[resumen_actividad["Grupo"].astype(str) == actividad][0]) + 1
            promedio_general = float(df[COLUMNA_OBJETIVO].mean())
            brecha = float(fila["TET_promedio"]) - promedio_general
            mensaje = [
                f"- Ocupa el puesto **{posicion} de {len(resumen_actividad)}** entre las actividades ordenadas "
                f"por TET promedio descendente.",
                f"- Su TET promedio está **{brecha * 100:+.2f} puntos porcentuales** respecto del promedio general "
                f"de la muestra ({promedio_general:.4f}).",
            ]
            if columna_sector and not observaciones_actividad.empty:
                sectores_actividad = observaciones_actividad[columna_sector].dropna().astype(str).unique().tolist()
                if sectores_actividad:
                    sector_actividad = sectores_actividad[0]
                    tet_sector = float(df[df[columna_sector].astype(str) == sector_actividad][COLUMNA_OBJETIVO].mean())
                    mensaje.append(
                        f"- Pertenece al sector **{sector_actividad}**, cuya TET promedio es **{tet_sector:.4f}** "
                        f"({(float(fila['TET_promedio']) - tet_sector) * 100:+.2f} puntos porcentuales de diferencia)."
                    )
            st.markdown("\n".join(mensaje))

    return resumen_sector, resumen_actividad


def pestana_territorio(df: pd.DataFrame, seleccion: Dict[str, Any]) -> pd.DataFrame:
    """Análisis de la TET agrupada por región o territorio."""
    columna_region = seleccion.get("columna_region")
    st.markdown("### Análisis territorial de la TET")

    if not columna_region:
        st.warning(
            "El archivo cargado no contiene ninguna columna geográfica, por lo que no es posible agrupar por región."
        )
        st.markdown(
            """
**Qué se necesita para habilitar esta sección**

Los *Agregados por sector económico* de la DIAN están organizados por actividad y sector, no por
territorio: no incluyen departamento, seccional ni municipio. Para el análisis regional se requiere una
de estas dos fuentes:

1. **Un archivo DIAN con desagregación territorial** — por ejemplo, los agregados de renta por
   *departamento* o por *dirección seccional*. Al cargarlo, la aplicación detecta la columna geográfica
   de forma automática y esta pestaña se activa sin ningún cambio de código.
2. **Su propio archivo con una columna de región** — si dispone de datos por contribuyente o por
   municipio, basta con que el Excel tenga una columna llamada `departamento`, `region`, `seccional`,
   `municipio` o `ciudad`.

Una vez cargado el archivo, seleccione la columna en la sección 2 y regrese a esta pestaña.
"""
        )
        return pd.DataFrame()

    resumen_region = analisis_por_grupo(df, columna_region)
    if resumen_region.empty:
        st.info("La columna seleccionada no produjo grupos válidos.")
        return pd.DataFrame()

    st.dataframe(resumen_region, **ANCHO, hide_index=True)

    grafico = resumen_region.sort_values("TET_promedio").copy()
    grafico["Etiqueta"] = grafico["Grupo"].map(acortar_etiqueta)
    promedio_general = float(df[COLUMNA_OBJETIVO].mean())

    figura = px.scatter(
        grafico,
        x="TET_promedio",
        y="Etiqueta",
        title="TET promedio por región",
        labels={"TET_promedio": "TET promedio", "Etiqueta": ""},
        custom_data=["Grupo", "Observaciones", "TET_mediana", "Desviacion"],
        color_discrete_sequence=[COLOR_PRIMARIO],
    )
    figura.update_traces(
        marker={"size": 13, "line": {"width": 2, "color": "white"}},
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>TET promedio: %{x:.4f}"
            "<br>Mediana: %{customdata[2]:.4f}<br>Desviación: %{customdata[3]:.4f}"
            "<br>Observaciones: %{customdata[1]}<extra></extra>"
        ),
    )
    figura.add_vline(
        x=promedio_general,
        line_dash="dot",
        line_color=COLOR_REFERENCIA,
        annotation_text=f"Promedio general {promedio_general:.4f}",
        annotation_position="top",
        annotation_font_color=COLOR_REFERENCIA,
    )
    figura.update_layout(
        height=max(380, 30 * len(grafico)),
        plot_bgcolor="white",
        margin={"l": 10, "r": 30, "t": 60, "b": 40},
    )
    figura.update_xaxes(gridcolor="#E8EAED", tickformat=".3f")
    figura.update_yaxes(showgrid=False)
    st.plotly_chart(figura, **ANCHO)

    mayor = resumen_region.iloc[0]
    menor = resumen_region.iloc[-1]
    st.markdown(
        f"- La región con mayor TET promedio es **{mayor['Grupo']}** ({mayor['TET_promedio']:.4f}); "
        f"la menor es **{menor['Grupo']}** ({menor['TET_promedio']:.4f}).\n"
        f"- Diferencia entre extremos: **{mayor['TET_promedio'] - menor['TET_promedio']:.4f}** "
        f"({(mayor['TET_promedio'] - menor['TET_promedio']) * 100:.2f} puntos porcentuales)."
    )
    return resumen_region


def clasificar_desviacion(z: float) -> str:
    """Clasifica la desviación de una empresa respecto de su sector."""
    magnitud = abs(z)
    if magnitud <= 1:
        return "Dentro del rango sectorial"
    if magnitud <= 2:
        return "Desviación moderada"
    return "Desviación alta"


def pestana_simulador(df: pd.DataFrame, seleccion: Dict[str, Any]) -> None:
    """Simulador: compara la TET de una empresa contra su sector o actividad."""
    st.markdown("### Simulador de TET para una empresa")
    st.caption(
        "Ingrese las cifras de una empresa concreta y compárelas con el comportamiento del sector o de la "
        "actividad económica correspondiente."
    )

    columna_sector = seleccion.get("columna_sector")
    columna_actividad = seleccion.get("columna_actividad")

    opciones_referencia: Dict[str, str] = {}
    if columna_sector:
        opciones_referencia["Sector económico"] = columna_sector
    if columna_actividad:
        opciones_referencia["Actividad económica"] = columna_actividad
    if not opciones_referencia:
        st.warning("Seleccione en la sección 2 una columna de sector o de actividad para habilitar la comparación.")
        return

    izquierda, derecha = st.columns([1, 1])
    with izquierda:
        st.markdown("**Datos de la empresa**")
        nombre_empresa = st.text_input("Nombre o identificación (opcional)", value="")
        ventas = st.number_input(
            "Ventas o ingresos del período",
            min_value=0.0,
            value=1_000.0,
            step=100.0,
            format="%.2f",
            help="Use la misma unidad del archivo cargado. Los agregados DIAN suelen expresarse en millones de pesos.",
        )
        renta_gravable = st.number_input(
            "Renta líquida gravable",
            min_value=0.0,
            value=200.0,
            step=10.0,
            format="%.2f",
        )
        impuesto = st.number_input(
            "Impuesto neto de renta",
            min_value=0.0,
            value=70.0,
            step=5.0,
            format="%.2f",
        )

    with derecha:
        st.markdown("**Referencia de comparación**")
        tipo_referencia = st.radio(
            "Comparar contra", list(opciones_referencia.keys()), horizontal=True, key="tipo_referencia"
        )
        columna_referencia = opciones_referencia[tipo_referencia]
        grupos = sorted(df[columna_referencia].dropna().astype(str).unique().tolist())
        if not grupos:
            st.warning("No hay grupos disponibles para comparar.")
            return
        grupo = st.selectbox(f"{tipo_referencia} de la empresa", grupos, key="grupo_referencia")

    if renta_gravable <= 0:
        st.error("La renta líquida gravable debe ser mayor que cero para calcular la TET.")
        return

    tet_empresa = impuesto / renta_gravable
    referencia = df[df[columna_referencia].astype(str) == grupo][COLUMNA_OBJETIVO]
    if referencia.empty:
        st.error("El grupo seleccionado no tiene observaciones válidas.")
        return

    media_grupo = float(referencia.mean())
    mediana_grupo = float(referencia.median())
    desviacion_grupo = float(referencia.std(ddof=1)) if len(referencia) > 1 else 0.0
    diferencia = tet_empresa - media_grupo
    z = diferencia / desviacion_grupo if desviacion_grupo > 0 else 0.0
    nivel = clasificar_desviacion(z)
    color_nivel = COLOR_ESTADO[nivel]
    percentil = float((referencia < tet_empresa).mean() * 100)
    efecto_pesos = diferencia * renta_gravable

    st.divider()
    indicadores = st.columns(4)
    indicadores[0].metric("TET de la empresa", f"{tet_empresa:.4f}", f"{tet_empresa * 100:.2f} %")
    indicadores[1].metric(f"TET promedio · {acortar_etiqueta(grupo, 28)}", f"{media_grupo:.4f}")
    indicadores[2].metric(
        "Diferencia", f"{diferencia:+.4f}", f"{diferencia * 100:+.2f} puntos porcentuales", delta_color="off"
    )
    indicadores[3].metric("Índice de desviación (z)", f"{z:+.2f}")

    st.markdown(
        f"<div style='padding:0.9rem 1.1rem;border-left:6px solid {color_nivel};background:#F7F8F9;'>"
        f"<strong style='color:{color_nivel};font-size:1.1rem;'>{nivel}</strong><br>"
        f"{'La empresa ' + nombre_empresa if nombre_empresa else 'La empresa'} presenta una TET de "
        f"<strong>{tet_empresa:.4f}</strong> frente a un promedio de <strong>{media_grupo:.4f}</strong> en "
        f"{tipo_referencia.lower()} <em>{grupo}</em>. Su valor se ubica en el percentil "
        f"<strong>{percentil:.0f}</strong> de la distribución del grupo ({len(referencia)} observaciones)."
        f"</div>",
        unsafe_allow_html=True,
    )

    st.caption(
        "El índice de desviación (z) mide cuántas desviaciones estándar separan a la empresa del promedio de su "
        "grupo: hasta 1 se considera dentro del rango; entre 1 y 2, moderada; por encima de 2, alta. "
        "**No es una calificación de riesgo fiscal de la DIAN ni un indicador de incumplimiento**, sino una medida "
        "estadística de distancia respecto del comportamiento sectorial observado en los datos agregados."
    )

    grafico_izquierda, grafico_derecha = st.columns([3, 2])
    with grafico_izquierda:
        figura = px.histogram(
            referencia.to_frame(name=COLUMNA_OBJETIVO),
            x=COLUMNA_OBJETIVO,
            nbins=25,
            title=f"Posición de la empresa dentro de {acortar_etiqueta(grupo, 40)}",
            labels={COLUMNA_OBJETIVO: "TET"},
            color_discrete_sequence=[COLOR_PRIMARIO],
        )
        figura.add_vline(
            x=media_grupo,
            line_dash="dot",
            line_color=COLOR_REFERENCIA,
            annotation_text=f"Promedio {media_grupo:.3f}",
            annotation_position="top left",
            annotation_font_color=COLOR_REFERENCIA,
        )
        figura.add_vline(
            x=tet_empresa,
            line_width=3,
            line_color=color_nivel,
            annotation_text=f"Empresa {tet_empresa:.3f}",
            annotation_position="top right",
            annotation_font_color=color_nivel,
        )
        figura.update_layout(bargap=0.05, yaxis_title="Frecuencia", plot_bgcolor="white", height=420)
        figura.update_xaxes(showgrid=False)
        figura.update_yaxes(gridcolor="#E8EAED")
        st.plotly_chart(figura, **ANCHO)

    with grafico_derecha:
        medidor = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=tet_empresa,
                number={"valueformat": ".4f"},
                delta={
                    "reference": media_grupo,
                    "valueformat": ".4f",
                    "increasing": {"color": COLOR_REFERENCIA},
                    "decreasing": {"color": COLOR_REFERENCIA},
                },
                title={"text": f"Nivel: {nivel}", "font": {"size": 16, "color": color_nivel}},
                gauge={
                    "axis": {
                        "range": [
                            max(0.0, min(float(referencia.min()), tet_empresa) - 0.05),
                            max(float(referencia.max()), tet_empresa) + 0.05,
                        ]
                    },
                    "bar": {"color": color_nivel},
                    "steps": [
                        {
                            "range": [
                                max(0.0, media_grupo - desviacion_grupo),
                                media_grupo + desviacion_grupo,
                            ],
                            "color": "#E4EFF3",
                        }
                    ],
                    "threshold": {
                        "line": {"color": COLOR_REFERENCIA, "width": 3},
                        "thickness": 0.85,
                        "value": media_grupo,
                    },
                },
            )
        )
        medidor.update_layout(height=420, margin={"l": 20, "r": 20, "t": 60, "b": 20})
        st.plotly_chart(medidor, **ANCHO)
        st.caption(
            "La banda sombreada corresponde a ±1 desviación estándar alrededor del promedio del grupo; "
            "la línea gris marca ese promedio."
        )

    st.markdown("#### Lectura en cifras")
    st.markdown(
        f"- Diferencia de **{diferencia * 100:+.2f} puntos porcentuales** frente al promedio de su "
        f"{tipo_referencia.lower()}.\n"
        f"- Sobre una renta líquida gravable de **{formatear_numero(renta_gravable)}**, esa diferencia equivale a "
        f"**{'+' if efecto_pesos >= 0 else '-'}{formatear_numero(abs(efecto_pesos))}** en las mismas unidades del archivo: es la brecha entre el impuesto declarado "
        f"y el que resultaría de aplicar la TET promedio del grupo.\n"
        f"- Mediana del grupo: **{mediana_grupo:.4f}** · desviación estándar: **{desviacion_grupo:.4f}** · "
        f"observaciones: **{formatear_numero(len(referencia), 0)}**."
    )
    if ventas > 0:
        st.markdown(
            f"- Con ventas de **{formatear_numero(ventas)}**, la carga tributaria sobre ingresos es de "
            f"**{impuesto / ventas:.4f}** ({impuesto / ventas * 100:.2f} %) y la renta líquida gravable representa "
            f"el **{renta_gravable / ventas * 100:.2f} %** de las ventas."
        )

    st.info(
        "Este simulador compara una empresa con agregados sectoriales. Una desviación no implica error ni "
        "incumplimiento: puede obedecer a descuentos tributarios, rentas exentas, pérdidas compensadas o a la "
        "composición particular de la actividad. Su utilidad es señalar dónde vale la pena revisar.",
        icon="ℹ️",
    )


def seccion_recta_regresion(df: pd.DataFrame, seleccion: Dict[str, Any]) -> None:
    """Recta de regresión simple entre una variable explicativa y la TET."""
    st.markdown("#### Recta de regresión: efecto marginal sobre la TET")

    candidatas = [c for c in seleccion["variables_numericas"] if c in df.columns]
    if not candidatas:
        st.info("Seleccione al menos una variable numérica en la sección 2 para estimar la recta.")
        return

    preferida = seleccion.get("columna_ingresos") if seleccion.get("columna_ingresos") in candidatas else candidatas[0]
    columna_x = st.selectbox(
        "Variable explicativa",
        options=candidatas,
        index=candidatas.index(preferida),
        key="variable_recta",
    )

    datos = df[[columna_x, COLUMNA_OBJETIVO]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(datos) < 10:
        st.warning("No hay suficientes observaciones válidas para estimar la recta.")
        return

    valores_x = datos[columna_x].astype(float)
    positivos = bool((valores_x > 0).all())
    asimetria = float(valores_x.skew()) if len(valores_x) > 2 else 0.0

    usar_log = st.checkbox(
        "Ajustar sobre el logaritmo de la variable (recomendado para magnitudes monetarias)",
        value=bool(positivos and abs(asimetria) > 2),
        disabled=not positivos,
        help=(
            "Las magnitudes monetarias abarcan varios órdenes de magnitud: unas pocas actividades enormes "
            "aplastan el resto de la nube. Con el logaritmo, la pendiente se interpreta como el cambio de la TET "
            "ante un aumento porcentual de la variable, que es la lectura económicamente útil."
        ),
        key="log_recta",
    )

    x = np.log(valores_x.to_numpy()) if usar_log else valores_x.to_numpy()
    y = datos[COLUMNA_OBJETIVO].astype(float).to_numpy()
    if float(np.std(x)) == 0.0:
        st.warning("La variable explicativa no presenta variación.")
        return

    pendiente, intercepto = np.polyfit(x, y, 1)
    predicho = pendiente * x + intercepto
    correlacion = float(np.corrcoef(x, y)[0, 1])
    r2 = float(correlacion**2)
    desviacion_x = float(np.std(x, ddof=1))

    metricas = st.columns(4)
    metricas[0].metric("Pendiente (b)", f"{pendiente:.4g}")
    metricas[1].metric("Intercepto (a)", f"{intercepto:.4f}")
    metricas[2].metric("Correlación (r)", f"{correlacion:+.4f}")
    metricas[3].metric("R² simple", f"{r2:.4f}")

    nombre_x = columna_x.replace("_", r"\_")
    termino_x = rf"\ln({nombre_x})" if usar_log else nombre_x
    st.latex(
        r"TET = "
        + f"{intercepto:.6f}"
        + (" + " if pendiente >= 0 else " - ")
        + f"{abs(pendiente):.4g}"
        + r" \cdot "
        + termino_x
    )

    orden = np.argsort(x)
    etiqueta_x = f"ln({columna_x})" if usar_log else columna_x.replace("_", " ")
    marco = pd.DataFrame({etiqueta_x: x, "TET": y})
    figura = px.scatter(
        marco,
        x=etiqueta_x,
        y="TET",
        title=f"Relación entre {columna_x} y la TET",
        color_discrete_sequence=[COLOR_PRIMARIO],
        opacity=0.6,
    )
    figura.add_scatter(
        x=x[orden],
        y=predicho[orden],
        mode="lines",
        name="Recta ajustada",
        line={"color": COLOR_SECUNDARIO, "width": 3},
    )
    figura.update_traces(selector={"mode": "markers"}, marker={"size": 7})
    figura.update_layout(
        plot_bgcolor="white",
        height=480,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    figura.update_xaxes(gridcolor="#E8EAED")
    figura.update_yaxes(gridcolor="#E8EAED")
    st.plotly_chart(figura, **ANCHO)

    lecturas: List[str] = []
    if usar_log:
        cambio_10 = pendiente * np.log(1.10)
        cambio_duplicar = pendiente * np.log(2.0)
        lecturas.append(
            f"- Por cada **aumento del 10 %** en `{columna_x}`, la TET "
            f"{'sube' if cambio_10 > 0 else 'baja'} en promedio **{abs(cambio_10) * 100:.4f} puntos "
            f"porcentuales**."
        )
        lecturas.append(
            f"- Si la variable **se duplica**, el cambio promedio es de "
            f"**{abs(cambio_duplicar) * 100:.4f} puntos porcentuales** "
            f"({'al alza' if cambio_duplicar > 0 else 'a la baja'})."
        )
    else:
        # Escala automática: la potencia de diez que hace legible el efecto.
        escala = 1.0
        if pendiente != 0:
            while abs(pendiente * escala) < 0.0001 and escala < 1e12:
                escala *= 10
        cambio = pendiente * escala
        lecturas.append(
            f"- Por cada **{formatear_numero(escala, 0)} unidades adicionales** de `{columna_x}`, la TET "
            f"{'aumenta' if cambio > 0 else 'disminuye'} en promedio **{abs(cambio) * 100:.4f} puntos "
            f"porcentuales**."
        )
    cambio_desviacion = pendiente * desviacion_x
    lecturas.append(
        f"- Ante una diferencia de **una desviación estándar** en la variable, la TET cambia en promedio "
        f"**{abs(cambio_desviacion) * 100:.4f} puntos porcentuales** "
        f"({'al alza' if cambio_desviacion > 0 else 'a la baja'})."
    )
    lecturas.append(
        f"- La recta explica el **{r2 * 100:.2f} %** de la variabilidad de la TET por sí sola "
        f"(correlación de {correlacion:+.4f} sobre {formatear_numero(len(datos), 0)} observaciones)."
    )
    st.markdown("\n".join(lecturas))
    st.caption(
        "La pendiente describe una **asociación promedio observada**, no un efecto causal: no significa que "
        "aumentar los ingresos cause un cambio en la tasa efectiva. Las cifras DIAN suelen estar expresadas en "
        "millones de pesos."
    )


def pestana_modelos(df: pd.DataFrame, seleccion: Dict[str, Any], configuracion: Dict[str, Any]) -> None:
    """Pestaña de entrenamiento, métricas e interpretación."""
    st.markdown("### 6. Modelos predictivos")

    seccion_recta_regresion(df, seleccion)
    st.divider()
    st.markdown("#### Comparación de modelos de aprendizaje automático")

    disponibles = list(obtener_modelos().keys())
    if not XGBOOST_DISPONIBLE:
        st.warning("xgboost no está instalado en este entorno; el modelo XGBoost no aparecerá en la comparación.")

    modelos_seleccionados = st.multiselect("Modelos a entrenar", options=disponibles, default=disponibles)
    columnas_numericas = seleccion["variables_numericas"]
    columnas_categoricas = seleccion["variables_categoricas"]

    st.caption(
        f"Variables numéricas: {', '.join(columnas_numericas) if columnas_numericas else 'ninguna'} · "
        f"Variables categóricas: {', '.join(columnas_categoricas) if columnas_categoricas else 'ninguna'} · "
        f"Prueba: {configuracion['porcentaje_prueba'] * 100:.0f}% · random_state={RANDOM_STATE}"
    )

    if len(df) < MINIMO_FILAS_MODELADO:
        st.error(
            f"Se requieren al menos {MINIMO_FILAS_MODELADO} observaciones válidas para entrenar modelos. "
            f"Actualmente hay {len(df)}."
        )
        return

    if st.button("Entrenar y comparar modelos", type="primary", **ANCHO):
        if not modelos_seleccionados:
            st.error("Seleccione al menos un modelo.")
            return
        if not columnas_numericas and not columnas_categoricas:
            st.error("Seleccione al menos una variable independiente en la sección 2.")
            return
        with st.spinner("Entrenando modelos y ejecutando validación cruzada..."):
            try:
                resultado = entrenar_modelos(
                    df,
                    columnas_numericas,
                    columnas_categoricas,
                    modelos_seleccionados,
                    porcentaje_prueba=configuracion["porcentaje_prueba"],
                    pliegues=configuracion["pliegues"],
                )
            except Exception as error:
                st.error(f"El entrenamiento falló: {error}")
                return
        st.session_state["resultado_entrenamiento"] = resultado

    resultado: Optional[ResultadoEntrenamiento] = st.session_state.get("resultado_entrenamiento")
    if resultado is None:
        st.info("Pulse «Entrenar y comparar modelos» para generar las métricas.")
        return

    for error in resultado.errores:
        st.warning(error)

    if resultado.metricas.empty:
        st.error("Ningún modelo pudo entrenarse con la configuración actual.")
        return

    st.markdown("#### Resultados del entrenamiento")
    tabla = resultado.metricas[["Modelo", "MAE", "RMSE", "R2", "R2_CV", "Desviacion_CV"]]
    st.dataframe(
        tabla.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R2": "{:.4f}", "R2_CV": "{:.4f}", "Desviacion_CV": "{:.4f}"}),
        **ANCHO,
        hide_index=True,
    )

    comparacion = px.bar(
        resultado.metricas,
        x="Modelo",
        y=["R2", "R2_CV"],
        barmode="group",
        title="R² en prueba frente a R² de validación cruzada",
        color_discrete_sequence=PALETA,
    )
    comparacion.update_layout(
        yaxis_title="R²",
        xaxis_title="",
        legend_title_text="",
        plot_bgcolor="white",
        bargap=0.35,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    comparacion.add_hline(y=0, line_width=1, line_color=COLOR_REFERENCIA)
    comparacion.update_yaxes(gridcolor="#E8EAED")
    comparacion.update_xaxes(showgrid=False)
    comparacion.for_each_trace(
        lambda traza: traza.update(name="R² en prueba" if traza.name == "R2" else "R² validación cruzada")
    )
    st.plotly_chart(comparacion, **ANCHO)
    st.caption(
        "Una barra naranja muy por debajo de cero indica que el modelo cambia radicalmente de una partición a "
        "otra: su desempeño en la muestra de prueba no es estable y debe interpretarse con cautela."
    )

    mejor_modelo = str(resultado.metricas.iloc[0]["Modelo"])
    st.success(f"Mejor modelo según R²: **{mejor_modelo}**")

    st.markdown("#### Dispersión de valores reales frente a predichos")
    columna_prediccion = f"Prediccion_{mejor_modelo}"
    if columna_prediccion in resultado.predicciones.columns:
        dispersion = px.scatter(
            resultado.predicciones,
            x="TET_real",
            y=columna_prediccion,
            title=f"TET real vs. TET predicha ({mejor_modelo})",
            labels={"TET_real": "TET observada", columna_prediccion: "TET predicha"},
            color_discrete_sequence=[COLOR_PRIMARIO],
            opacity=0.7,
        )
        minimo = float(min(resultado.predicciones["TET_real"].min(), resultado.predicciones[columna_prediccion].min()))
        maximo = float(max(resultado.predicciones["TET_real"].max(), resultado.predicciones[columna_prediccion].max()))
        dispersion.add_shape(type="line", x0=minimo, y0=minimo, x1=maximo, y1=maximo, line={"dash": "dash", "color": "#888"})
        st.plotly_chart(dispersion, **ANCHO)

    st.markdown("#### 13. Importancia de variables")
    modelo_importancia = st.selectbox(
        "Modelo para el análisis de importancia", options=list(resultado.pipelines.keys()), index=0
    )
    tabla_importancia = importancia_variables(resultado.pipelines[modelo_importancia])
    if tabla_importancia.empty:
        st.info("El modelo seleccionado no expone importancias ni coeficientes.")
    else:
        columna_valor = tabla_importancia.columns[-1]
        principales = tabla_importancia.head(20).copy()
        principales["Etiqueta"] = principales["Variable"].map(
            lambda nombre: acortar_etiqueta(str(nombre).split("__", 1)[-1])
        )
        figura_importancia = px.bar(
            principales,
            x=columna_valor,
            y="Etiqueta",
            orientation="h",
            title=f"Ranking de variables — {modelo_importancia}",
            labels={"Etiqueta": ""},
            custom_data=["Variable"],
            color_discrete_sequence=[COLOR_PRIMARIO],
        )
        figura_importancia.update_traces(
            hovertemplate="<b>%{customdata[0]}</b><br>" + columna_valor + ": %{x:.4f}<extra></extra>"
        )
        figura_importancia.update_layout(
            height=max(360, 30 * len(principales)),
            plot_bgcolor="white",
            yaxis={"categoryorder": "total ascending"},
            margin={"l": 10, "r": 30, "t": 60, "b": 40},
        )
        figura_importancia.update_xaxes(gridcolor="#E8EAED")
        figura_importancia.update_yaxes(showgrid=False)
        st.plotly_chart(figura_importancia, **ANCHO)
        st.dataframe(
            principales[["Ranking", "Variable", columna_valor]], **ANCHO, hide_index=True
        )
        st.session_state["importancia"] = tabla_importancia

    if SHAP_DISPONIBLE:
        with st.expander("Explicabilidad avanzada con SHAP (opcional)"):
            st.caption(
                "SHAP estima la contribución marginal promedio de cada variable a las predicciones del modelo. "
                "El cálculo puede tardar varios segundos."
            )
            if st.button("Calcular valores SHAP", key="shap"):
                _mostrar_shap(resultado, modelo_importancia, df)
    else:
        st.caption("SHAP no está instalado. Instale `shap` para habilitar la explicabilidad avanzada.")

    st.markdown("### 7. Interpretación automática")
    for frase in interpretaciones_automaticas(resultado):
        st.markdown(f"- {frase}")


def _mostrar_shap(resultado: ResultadoEntrenamiento, nombre_modelo: str, df: pd.DataFrame) -> None:
    """Calcula y grafica la importancia media absoluta de SHAP."""
    try:
        pipeline = resultado.pipelines[nombre_modelo]
        predictoras = resultado.columnas_numericas + resultado.columnas_categoricas
        muestra = df[predictoras].sample(min(200, len(df)), random_state=RANDOM_STATE)
        matriz = pipeline.named_steps["preprocesamiento"].transform(muestra)
        modelo = pipeline.named_steps["modelo"]
        explicador = shap.Explainer(modelo, matriz)
        valores = explicador(matriz)
        importancia = np.abs(valores.values).mean(axis=0)
        nombres = nombres_de_caracteristicas(pipeline)
        longitud = min(len(nombres), len(importancia))
        tabla = pd.DataFrame({"Variable": nombres[:longitud], "SHAP_medio_absoluto": importancia[:longitud]})
        tabla = tabla.sort_values("SHAP_medio_absoluto", ascending=False).head(20)
        figura = px.bar(
            tabla,
            x="SHAP_medio_absoluto",
            y="Variable",
            orientation="h",
            title=f"Contribución media absoluta (SHAP) — {nombre_modelo}",
            color_discrete_sequence=[COLOR_PRIMARIO],
        )
        figura.update_layout(height=max(340, 24 * len(tabla)), yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(figura, **ANCHO)
    except Exception as error:  # pragma: no cover - SHAP no soporta todos los modelos
        st.warning(f"No fue posible calcular los valores SHAP para este modelo: {error}")


def pestana_exportacion(
    limpieza: ResultadoLimpieza,
    resumen_sector: pd.DataFrame,
    resumen_actividad: pd.DataFrame,
    resumen: Dict[str, Any],
    resumen_region: Optional[pd.DataFrame] = None,
) -> None:
    """Pestaña de exportación de resultados."""
    st.markdown("### 8. Exportación de resultados")
    st.caption("Todos los archivos se descargan en formato CSV con codificación UTF-8 compatible con Excel.")

    resultado: Optional[ResultadoEntrenamiento] = st.session_state.get("resultado_entrenamiento")

    izquierda, derecha = st.columns(2)
    with izquierda:
        boton_descarga("Datos procesados (con TET)", limpieza.datos_procesados, "tet_datos_procesados.csv", "d1")
        boton_descarga("Bitácora de limpieza", limpieza.bitacora, "tet_bitacora_limpieza.csv", "d2")
        boton_descarga("Resumen sectorial", resumen_sector, "tet_resumen_sectorial.csv", "d3")
        boton_descarga("Resumen por actividad", resumen_actividad, "tet_resumen_actividad.csv", "d4")
        boton_descarga(
            "Resumen por región",
            resumen_region if resumen_region is not None else pd.DataFrame(),
            "tet_resumen_region.csv",
            "d9",
        )
    with derecha:
        metricas = resultado.metricas if resultado is not None else pd.DataFrame()
        predicciones = resultado.predicciones if resultado is not None else pd.DataFrame()
        importancia = st.session_state.get("importancia", pd.DataFrame())
        boton_descarga("Resultados de los modelos", metricas, "tet_resultados_modelos.csv", "d5")
        boton_descarga("Predicciones del conjunto de prueba", predicciones, "tet_predicciones.csv", "d6")
        boton_descarga("Importancia de variables", importancia, "tet_importancia_variables.csv", "d7")
        indicadores = pd.DataFrame(
            [
                {"Indicador": "Registros iniciales", "Valor": resumen["registros_iniciales"]},
                {"Indicador": "Registros válidos", "Valor": resumen["registros_validos"]},
                {"Indicador": "TET promedio", "Valor": resumen["promedio"]},
                {"Indicador": "TET mediana", "Valor": resumen["mediana"]},
                {"Indicador": "TET mínima", "Valor": resumen["minimo"]},
                {"Indicador": "TET máxima", "Valor": resumen["maximo"]},
                {"Indicador": "Desviación estándar", "Valor": resumen["desviacion"]},
                *[{"Indicador": nombre, "Valor": valor} for nombre, valor in resumen["percentiles"].items()],
            ]
        )
        boton_descarga("Métricas descriptivas", indicadores, "tet_metricas_descriptivas.csv", "d8")

    if resultado is not None and resultado.pipelines:
        st.markdown("#### Modelo entrenado")
        nombre_modelo = str(resultado.metricas.iloc[0]["Modelo"])
        try:
            import joblib

            memoria = io.BytesIO()
            joblib.dump(resultado.pipelines[nombre_modelo], memoria)
            st.download_button(
                f"Descargar pipeline entrenado ({nombre_modelo}) en formato joblib",
                data=memoria.getvalue(),
                file_name="tet_mejor_modelo.joblib",
                mime="application/octet-stream",
                **ANCHO,
            )
        except Exception as error:  # pragma: no cover
            st.caption(f"No fue posible serializar el modelo: {error}")


def aplicar_estilo_institucional() -> None:
    """Inyecta los acentos de color institucional en la interfaz."""
    st.markdown(
        f"""
        <style>
        h1, h2, h3 {{ color: {COLOR_INSTITUCIONAL}; }}
        div[data-testid="stMetricValue"] {{ color: {COLOR_INSTITUCIONAL}; }}
        div[data-testid="stSidebarUserContent"] h2,
        div[data-testid="stSidebarUserContent"] h3 {{ color: {COLOR_INSTITUCIONAL}; }}
        .stTabs [aria-selected="true"] {{ color: {COLOR_INSTITUCIONAL} !important; }}
        .encabezado-tet {{
            border-bottom: 3px solid {COLOR_INSTITUCIONAL_NARANJA};
            padding-bottom: 0.6rem;
            margin-bottom: 1.2rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def mostrar_encabezado() -> None:
    """Encabezado con el logo institucional, cuando está disponible."""
    logo = ruta_logo()
    if logo is not None:
        columna_logo, columna_titulo = st.columns([1, 4])
        with columna_logo:
            st.image(str(logo), width=230)
        with columna_titulo:
            st.title("Analítica de TET")
            st.caption("Plataforma académica para análisis y predicción de la Tasa Efectiva de Tributación")
    else:
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:1rem;">
              <div style="width:10px;height:64px;background:{COLOR_INSTITUCIONAL};border-radius:2px;"></div>
              <div>
                <div style="font-size:0.95rem;letter-spacing:0.08em;color:{COLOR_INSTITUCIONAL_GRIS};">
                  UNIVERSIDAD CATÓLICA
                </div>
                <div style="font-size:1.6rem;font-weight:700;line-height:1.1;">
                  <span style="color:{COLOR_INSTITUCIONAL};">LUIS</span><span
                   style="color:{COLOR_INSTITUCIONAL_NARANJA};">AMIGÓ</span>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.title("Analítica de TET")
        st.caption("Plataforma académica para análisis y predicción de la Tasa Efectiva de Tributación")
        st.caption(
            "Para usar el logo oficial, guarde la imagen como **assets/logo.png** en la carpeta del proyecto; "
            "la aplicación lo detecta automáticamente al recargar."
        )
    st.markdown('<div class="encabezado-tet"></div>', unsafe_allow_html=True)


def notas_metodologicas() -> None:
    """Advertencias de rigor científico."""
    with st.expander("Notas metodológicas y limitaciones", expanded=False):
        st.markdown(
            """
- Los modelos presentados son **predictivos, no causales**: identifican asociaciones y patrones estadísticos,
  no relaciones de causa y efecto entre las variables tributarias y la TET.
- Los resultados dependen de la **calidad y representatividad** de los datos cargados. Los agregados DIAN
  corresponden a totales por actividad o sector, no a declarantes individuales.
- La TET se calcula bajo una **definición operacional específica**: impuesto neto de renta sobre renta líquida
  gravable. Otras definiciones (por ejemplo, sobre ingresos o sobre utilidad contable) producen resultados distintos.
- Un R² bajo o moderado **no invalida el análisis**; indica que las variables disponibles explican parcialmente la
  variabilidad de la TET.
- Se comparan **múltiples modelos** y se reportan explícitamente los tamaños de los conjuntos de entrenamiento,
  prueba y validación cruzada.
- La aplicación **no ejecuta código** proveniente del archivo cargado: únicamente lee valores de celdas.
"""
        )


# ---------------------------------------------------------------------------
# Aplicación principal
# ---------------------------------------------------------------------------


def main() -> None:
    """Punto de entrada de la aplicación Streamlit."""
    st.set_page_config(page_title="TET Analytics", page_icon="📊", layout="wide")
    aplicar_estilo_institucional()
    mostrar_encabezado()

    configuracion = render_barra_lateral()
    notas_metodologicas()

    if configuracion.get("archivo") is None:
        st.info(
            "Cargue en la barra lateral un archivo Excel con los agregados tributarios de la DIAN para iniciar el "
            "análisis. La aplicación detectará automáticamente la hoja, la fila de encabezado y las columnas "
            "tributarias relevantes."
        )
        return

    df_original = seccion_carga(configuracion)
    if df_original is None:
        return

    df_normalizado, _ = normalizar_columnas(df_original)
    deteccion = detectar_columnas(df_normalizado)

    seleccion = seccion_variables(df_normalizado, deteccion)
    if seleccion is None:
        return

    columnas_numericas_limpieza = list(
        dict.fromkeys(seleccion["variables_numericas"] + [seleccion["columna_impuesto"], seleccion["columna_renta"]])
    )
    columnas_categoricas_limpieza = list(
        dict.fromkeys(
            [
                c
                for c in [
                    seleccion["columna_sector"],
                    seleccion["columna_actividad"],
                    seleccion.get("columna_region"),
                ]
                if c
            ]
            + seleccion["variables_categoricas"]
        )
    )

    limpieza = limpiar_y_calcular_tet(
        df_original,
        seleccion["columna_impuesto"],
        seleccion["columna_renta"],
        columnas_numericas_limpieza,
        columnas_categoricas_limpieza,
        limite_superior_tet=configuracion.get("limite_superior"),
        excluir_tet_negativa=configuracion.get("excluir_negativas", True),
    )

    df_procesado = limpieza.datos_procesados
    if df_procesado.empty or COLUMNA_OBJETIVO not in df_procesado.columns:
        st.error(
            "Tras la depuración no quedaron observaciones válidas para calcular la TET. Revise las columnas "
            "seleccionadas y los filtros aplicados en la barra lateral."
        )
        st.dataframe(limpieza.bitacora, **ANCHO, hide_index=True)
        return

    if seleccion.get("usar_derivadas"):
        base_derivadas = list(seleccion["variables_numericas"])
        if not seleccion.get("excluir_componentes"):
            base_derivadas += [seleccion["columna_impuesto"], seleccion["columna_renta"]]
        df_procesado, columnas_derivadas = agregar_variables_derivadas(
            df_procesado, base_derivadas, seleccion.get("columna_ingresos")
        )
        limpieza.datos_procesados = df_procesado
        seleccion["variables_numericas"] = list(
            dict.fromkeys(list(seleccion["variables_numericas"]) + columnas_derivadas)
        )
        if columnas_derivadas:
            st.caption(
                f"Variables derivadas incorporadas al modelado ({len(columnas_derivadas)}): "
                + ", ".join(columnas_derivadas)
            )

    resumen = resumen_descriptivo(df_procesado, registros_iniciales=len(df_original))
    seccion_indicadores(resumen)

    pestanas = st.tabs(
        ["Exploración", "Sectores", "Territorio", "Simulador", "Modelos predictivos", "Exportación"]
    )
    with pestanas[0]:
        st.markdown("## 4. Exploración")
        pestana_exploracion(df_procesado, resumen, limpieza)
    with pestanas[1]:
        resumen_sector, resumen_actividad = pestana_sectores(df_procesado, seleccion)
    with pestanas[2]:
        resumen_region = pestana_territorio(df_procesado, seleccion)
    with pestanas[3]:
        pestana_simulador(df_procesado, seleccion)
    with pestanas[4]:
        pestana_modelos(df_procesado, seleccion, configuracion)
    with pestanas[5]:
        pestana_exportacion(limpieza, resumen_sector, resumen_actividad, resumen, resumen_region)


if __name__ == "__main__":
    main()
