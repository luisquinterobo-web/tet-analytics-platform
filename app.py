import re
from io import BytesIO
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

PRIMARY = "#007C92"
DARK = "#005B6E"
ACCENT = "#F5A623"
SOFT = "#F3F7F8"

st.set_page_config(page_title="TET Analytics", page_icon="📊", layout="wide")

st.markdown(
    f"""
    <style>
    .stApp {{ background: linear-gradient(180deg, #ffffff 0%, {SOFT} 100%); }}
    .title {{ color:{PRIMARY}; font-size:2.7rem; font-weight:800; line-height:1.05; }}
    .subtitle {{ color:{DARK}; font-size:1.05rem; font-weight:500; }}
    .card {{ background:white; border-left:8px solid {ACCENT}; border-radius:14px; padding:1rem; box-shadow:0 2px 12px rgba(0,0,0,.06); }}
    </style>
    """,
    unsafe_allow_html=True,
)

def clean_name(value):
    text = str(value).lower().strip()
    for a, b in {"á":"a","é":"e","í":"i","ó":"o","ú":"u","ñ":"n","ü":"u"}.items():
        text = text.replace(a, b)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_")

def find_column(columns, required_terms, optional_terms=None):
    optional_terms = optional_terms or []
    candidates = []
    for col in columns:
        if all(term in col for term in required_terms):
            score = sum(term in col for term in optional_terms)
            candidates.append((score, len(col), col))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return candidates[0][2]

def read_excel_flex(uploaded_file, sheet_name, header_row):
    if header_row is None:
        raw = pd.read_excel(uploaded_file, sheet_name=sheet_name, header=None)
        keywords = ["sector", "actividad", "ingres", "renta", "impuesto", "patrimonio", "deduccion", "costos"]
        best_row, best_score = 0, -1
        for idx in range(min(10, len(raw))):
            values = [clean_name(v) for v in raw.iloc[idx].tolist()]
            score = sum(any(k in v for k in keywords) for v in values)
            if score > best_score:
                best_row, best_score = idx, score
        df = raw.iloc[best_row + 1:].copy()
        df.columns = [clean_name(v) for v in raw.iloc[best_row].tolist()]
        return df
    return pd.read_excel(uploaded_file, sheet_name=sheet_name, header=header_row)

def prepare_dataframe(df):
    out = df.copy()
    out.columns = [clean_name(c) for c in out.columns]
    out = out.drop(columns=[c for c in out.columns if c in {"", "nan"} or c.startswith("unnamed")], errors="ignore")
    out = out.dropna(how="all")
    out = out.loc[:, ~pd.Index(out.columns).duplicated()]
    return out

def coerce_numeric(series):
    if series.dtype == "object":
        cleaned = (
            series.astype(str)
            .str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False)
            .str.replace(r"[^\d\.\-]", "", regex=True)
        )
        return pd.to_numeric(cleaned, errors="coerce")
    return pd.to_numeric(series, errors="coerce")

def calculate_tet(df, col_tax, col_income, col_gross_income=None):
    out = df.copy()
    out[col_tax] = coerce_numeric(out[col_tax])
    out[col_income] = coerce_numeric(out[col_income])
    if col_gross_income and col_gross_income in out.columns:
        out[col_gross_income] = coerce_numeric(out[col_gross_income])
    out["tet"] = out[col_tax] / out[col_income]
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=["tet", col_tax, col_income])
    out = out[out[col_income] > 0]
    out = out[out["tet"].between(0, 1)]
    return out

def excel_bytes(df, results=None):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="datos_procesados", index=False)
        if results is not None and not results.empty:
            results.to_excel(writer, sheet_name="metricas_modelos", index=False)
    return output.getvalue()

def build_models():
    models = {
        "Regresión lineal": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=350, learning_rate=0.05, max_depth=4,
            subsample=0.9, colsample_bytree=0.9,
            objective="reg:squarederror", random_state=42
        )
    return models

def train_and_evaluate(df, target, feature_cols, test_size):
    data = df[feature_cols + [target]].copy().dropna(subset=[target])
    if len(data) < 10:
        raise ValueError("Se requieren al menos 10 registros válidos para entrenar modelos.")
    X = data[feature_cols]
    y = data[target]
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]
    numeric_transformer = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_transformer = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    preprocessor = ColumnTransformer([("num", numeric_transformer, numeric_features), ("cat", categorical_transformer, categorical_features)])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    rows = []
    fitted = {}
    for name, model in build_models().items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "Modelo": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2": r2_score(y_test, pred),
        })
        fitted[name] = pipe
    results = pd.DataFrame(rows).sort_values(["RMSE", "MAE"], ascending=True).reset_index(drop=True)
    return results, fitted

left, right = st.columns([0.9, 4.1])
with left:
    try:
        st.image("assets/logo_universidad_luis_amigo.jpg", use_container_width=True)
    except Exception:
        st.markdown("### 🎓")
with right:
    st.markdown('<div class="title">TET Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Plataforma académica para análisis y predicción de la Tasa Efectiva de Tributación</div>', unsafe_allow_html=True)
    st.caption("Producto tecnológico de investigación tributaria para personas jurídicas colombianas.")

with st.sidebar:
    st.header("⚙️ Configuración")
    uploaded = st.file_uploader("Subir archivo Excel DIAN", type=["xlsx", "xls"])
    header_option = st.selectbox(
        "Fila de encabezados",
        ["Detectar automáticamente", "Fila 1", "Fila 2", "Fila 3", "Fila 4", "Fila 5"],
        index=0,
    )
    test_size = st.slider("Porcentaje de prueba", 0.10, 0.40, 0.20, 0.05)
    st.markdown("**Fórmula:** `TET = impuesto_neto_de_renta / renta_liquida_gravable`")

if uploaded is None:
    st.info("Suba un archivo Excel de agregados DIAN para iniciar.")
    st.markdown(
        '<div class="card"><b>Flujo científico:</b><br>Datos DIAN → limpieza automática → cálculo TET → análisis exploratorio → modelos predictivos → descarga de resultados.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

try:
    xls = pd.ExcelFile(uploaded)
    sheet = st.sidebar.selectbox("Hoja de Excel", xls.sheet_names, index=0)
    header_map = {"Detectar automáticamente": None, "Fila 1": 0, "Fila 2": 1, "Fila 3": 2, "Fila 4": 3, "Fila 5": 4}
    raw_df = read_excel_flex(uploaded, sheet, header_map[header_option])
    df = prepare_dataframe(raw_df)
    st.success(f"Archivo cargado. Registros iniciales: {len(df):,}. Columnas: {len(df.columns):,}.")

    with st.expander("Ver columnas detectadas"):
        st.write(df.columns.tolist())

    cols = df.columns.tolist()
    col_renta_auto = find_column(cols, ["renta", "liquida"], ["gravable"])
    col_impuesto_auto = find_column(cols, ["impuesto"], ["neto", "renta", "sin", "adicionado"])
    col_ingresos_auto = find_column(cols, ["ingres"], ["brutos", "total"])
    col_sector_auto = find_column(cols, ["sector"], ["economico"])
    col_actividad_auto = find_column(cols, ["actividad"], ["economica"])

    st.subheader("1. Selección de variables tributarias")
    c1, c2, c3 = st.columns(3)
    with c1:
        col_renta = st.selectbox("Renta líquida gravable", cols, index=cols.index(col_renta_auto) if col_renta_auto in cols else 0)
    with c2:
        col_impuesto = st.selectbox("Impuesto neto de renta", cols, index=cols.index(col_impuesto_auto) if col_impuesto_auto in cols else 0)
    with c3:
        ingreso_options = ["No disponible"] + cols
        col_ingresos = st.selectbox("Ingresos brutos", ingreso_options, index=ingreso_options.index(col_ingresos_auto) if col_ingresos_auto else 0)

    c4, c5 = st.columns(2)
    with c4:
        sector_options = ["No disponible"] + cols
        col_sector = st.selectbox("Sector económico", sector_options, index=sector_options.index(col_sector_auto) if col_sector_auto else 0)
    with c5:
        actividad_options = ["No disponible"] + cols
        col_actividad = st.selectbox("Actividad económica", actividad_options, index=actividad_options.index(col_actividad_auto) if col_actividad_auto else 0)

    col_ingresos_real = None if col_ingresos == "No disponible" else col_ingresos
    col_sector_real = None if col_sector == "No disponible" else col_sector
    col_actividad_real = None if col_actividad == "No disponible" else col_actividad

    processed = calculate_tet(df, col_impuesto, col_renta, col_ingresos_real)

    st.subheader("2. Indicadores principales")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Registros válidos", f"{len(processed):,}")
    m2.metric("TET promedio", f"{processed['tet'].mean():.4f}")
    m3.metric("TET mediana", f"{processed['tet'].median():.4f}")
    m4.metric("TET máxima", f"{processed['tet'].max():.4f}")

    tabs = st.tabs(["📊 Exploración", "🏢 Sectores", "🤖 Modelos predictivos", "⬇️ Exportación", "📘 Metodología"])

    with tabs[0]:
        st.subheader("Distribución de la TET")
        fig = px.histogram(processed, x="tet", nbins=50, title="Histograma de la TET", color_discrete_sequence=[PRIMARY])
        fig.update_layout(xaxis_title="TET", yaxis_title="Frecuencia")
        st.plotly_chart(fig, use_container_width=True)
        if col_ingresos_real:
            fig2 = px.scatter(processed, x=col_ingresos_real, y="tet", color=col_sector_real if col_sector_real else None, title="Ingresos brutos vs. TET")
            st.plotly_chart(fig2, use_container_width=True)
        visible = [c for c in [col_sector_real, col_actividad_real, col_ingresos_real, col_renta, col_impuesto, "tet"] if c]
        st.dataframe(processed[visible].head(100), use_container_width=True)

    with tabs[1]:
        if col_sector_real:
            sector_summary = processed.groupby(col_sector_real).agg(registros=("tet", "size"), tet_promedio=("tet", "mean"), tet_mediana=("tet", "median"), tet_maxima=("tet", "max")).sort_values("tet_promedio", ascending=False).reset_index()
            fig3 = px.bar(sector_summary, x=col_sector_real, y="tet_promedio", color="tet_promedio", title="Carga tributaria efectiva promedio por sector", color_continuous_scale=["#DCEFF2", PRIMARY, DARK])
            st.plotly_chart(fig3, use_container_width=True)
            st.dataframe(sector_summary, use_container_width=True)
        else:
            st.warning("No se seleccionó columna de sector económico.")

    with tabs[2]:
        st.subheader("Entrenamiento de modelos")
        candidates = []
        for col in [col_ingresos_real, col_renta, col_impuesto, col_sector_real, col_actividad_real]:
            if col and col not in candidates:
                candidates.append(col)
        numeric_candidates = [col for col in processed.columns if col != "tet" and pd.api.types.is_numeric_dtype(processed[col])]
        selected = st.multiselect("Variables independientes", options=list(dict.fromkeys(candidates + numeric_candidates)), default=candidates)
        if st.button("Entrenar modelos", type="primary"):
            with st.spinner("Entrenando modelos..."):
                results, fitted = train_and_evaluate(processed, "tet", selected, test_size)
            st.session_state["model_results"] = results
            st.success("Modelos entrenados.")
        if "model_results" in st.session_state:
            results = st.session_state["model_results"]
            st.dataframe(results, use_container_width=True)
            fig4 = px.bar(results, x="Modelo", y="R2", color="R2", title="Comparación por R²", color_continuous_scale=["#F7E3B0", ACCENT, PRIMARY])
            st.plotly_chart(fig4, use_container_width=True)
            best = results.iloc[0]
            st.info(f"Mejor modelo por RMSE: **{best['Modelo']}** | MAE={best['MAE']:.6f} | RMSE={best['RMSE']:.6f} | R²={best['R2']:.4f}")

    with tabs[3]:
        results_export = st.session_state.get("model_results", pd.DataFrame())
        st.download_button("Descargar Excel procesado", data=excel_bytes(processed, results_export), file_name="tet_analytics_resultados.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.download_button("Descargar CSV procesado", data=processed.to_csv(index=False).encode("utf-8"), file_name="tet_analytics_datos_procesados.csv", mime="text/csv")

    with tabs[4]:
        st.markdown("""
        ### Fundamento metodológico

        Investigación cuantitativa, aplicada, descriptiva, predictiva y computacional.

        **Variable dependiente:** Tasa Efectiva de Tributación.

        **Fórmula:** TET = impuesto neto de renta / renta líquida gravable.

        **Modelos:** Regresión lineal, Random Forest, Gradient Boosting y XGBoost.

        **Métricas:** MAE, RMSE y R².
        """)

except Exception as exc:
    st.error("No fue posible procesar el archivo.")
    st.exception(exc)
