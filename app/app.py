import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import (
    roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)
import os
import sys

# Paths absolutos relativos a este archivo
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELO_PATH = os.path.join(BASE_DIR, "modelo_final.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")
DATA_SPLITS_PATH = os.path.join(BASE_DIR, "data_splits.pkl")

# HourFeatureAdder debe estar en scope antes de cargar el pkl con joblib
sys.path.insert(0, BASE_DIR)
from transformers import HourFeatureAdder  # noqa: E402 (import after sys.path)

# ─── Configuración de la página ───────────────────────────────────────────────
st.set_page_config(
    page_title="Detector de Fraude Bancario",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Estilos ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        border-left: 4px solid #5B8DB8;
        margin-bottom: 0.5rem;
    }
    .fraude-alert {
        background: #fff0f0;
        border-radius: 10px;
        padding: 1.5rem;
        border-left: 4px solid #E05C5C;
        font-size: 1.1rem;
        color: #333333;
    }
    .legitima-ok {
        background: #f0fff4;
        border-radius: 10px;
        padding: 1.5rem;
        border-left: 4px solid #2ecc71;
        font-size: 1.1rem;
        color: #333333;
    }
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #333;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ─── Carga del modelo ─────────────────────────────────────────────────────────
@st.cache_resource
def cargar_modelo():
    return joblib.load(MODELO_PATH)

@st.cache_data
def cargar_datos():
    df = pd.read_csv(DATA_PATH)
    return df

@st.cache_data
def cargar_splits():
    """Carga el test set guardado en data_splits.pkl para el dashboard."""
    X_train, X_test, y_train, y_test = joblib.load(DATA_SPLITS_PATH)
    return X_test, y_test

try:
    modelo_final = cargar_modelo()
    pipeline = modelo_final["pipeline"]
    threshold = modelo_final["threshold"]
    metricas = modelo_final["metricas"]
    modelo_cargado = True
except FileNotFoundError:
    modelo_cargado = False

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 Detector de Fraude")
    st.markdown("---")
    pagina = st.radio(
        "Navegación",
        ["🏠 Inicio", "🔍 Predecir transacción", "📊 Dashboard del modelo", "ℹ️ Sobre el proyecto"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    if modelo_cargado:
        st.success("Modelo cargado ✓")
        st.caption(f"Threshold: {threshold:.2f}")
    else:
        st.error("modelo_final.pkl no encontrado")

# ═══════════════════════════════════════════════════════════════════════════════
# PÁGINA 1: INICIO
# ═══════════════════════════════════════════════════════════════════════════════
if pagina == "🏠 Inicio":
    st.title("🔍 Detección de Fraude Bancario con Machine Learning")
    st.markdown("""
    Este proyecto aplica técnicas de Machine Learning para detectar transacciones 
    fraudulentas en datos reales de tarjetas de crédito.
    """)

    col1, col2, col3, col4 = st.columns(4)

    if modelo_cargado:
        with col1:
            st.metric("AUC-ROC", f"{metricas['AUC-ROC']:.4f}", help="Capacidad discriminante del modelo")
        with col2:
            st.metric("PR-AUC", f"{metricas['PR-AUC']:.4f}", help="Precision-Recall AUC — métrica principal en datasets desbalanceados")
        with col3:
            st.metric("Recall (fraude)", f"{metricas['Recall']:.4f}", help="% de fraudes detectados correctamente")
        with col4:
            st.metric("F1 (fraude)", f"{metricas['F1']:.4f}", help="Balance entre Precision y Recall")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### ¿Qué hace este modelo?")
        st.markdown("""
        - Analiza **30 características** de cada transacción
        - Detecta patrones asociados a comportamiento fraudulento
        - Genera una **probabilidad de fraude** entre 0 y 1
        - Clasifica la transacción usando un **threshold optimizado**
        """)

    with col_b:
        st.markdown("### Stack tecnológico")
        st.markdown("""
        - **Modelo:** XGBoost con SMOTE para manejo del desbalance
        - **Preprocesamiento:** RobustScaler + ColumnTransformer
        - **Métricas:** PR-AUC, AUC-ROC, F1, Recall
        - **Deploy:** Streamlit Cloud
        """)

    st.markdown("---")
    st.markdown("### Pipeline del proyecto")
    cols = st.columns(5)
    pasos = [
        ("📥", "EDA", "Exploración y análisis de datos"),
        ("⚙️", "Preprocesamiento", "Normalización + SMOTE"),
        ("🤖", "Modelado", "LR → RF → XGBoost"),
        ("🎯", "Threshold tuning", "Optimización de corte"),
        ("🚀", "Deploy", "App interactiva"),
    ]
    for col, (icono, titulo, desc) in zip(cols, pasos):
        with col:
            st.markdown(f"**{icono} {titulo}**")
            st.caption(desc)

# ═══════════════════════════════════════════════════════════════════════════════
# PÁGINA 2: PREDECIR TRANSACCIÓN
# ═══════════════════════════════════════════════════════════════════════════════
elif pagina == "🔍 Predecir transacción":
    st.title("🔍 Predecir una transacción")
    st.markdown("Ingresá los datos de una transacción para saber si es fraudulenta.")

    if not modelo_cargado:
        st.error("El modelo no está cargado. Verificá que modelo_final.pkl existe.")
        st.stop()

    # Intentar cargar datos reales para ejemplos
    try:
        df_raw = cargar_datos()
        tiene_datos = True
    except FileNotFoundError:
        tiene_datos = False

    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown("#### Datos de la transacción")

        if tiene_datos:
            modo = st.selectbox(
                "Modo de ingreso",
                ["Ejemplo legítimo (del dataset)", "Ejemplo de fraude (del dataset)", "Ingresar manualmente"]
            )

            if modo == "Ejemplo legítimo (del dataset)":
                muestra = df_raw[df_raw["Class"] == 0].sample(1, random_state=np.random.randint(1000))
            elif modo == "Ejemplo de fraude (del dataset)":
                muestra = df_raw[df_raw["Class"] == 1].sample(1, random_state=np.random.randint(1000))
            else:
                muestra = None
        else:
            modo = "Ingresar manualmente"
            muestra = None

        with st.form("form_transaccion"):
            if muestra is not None:
                amount_val = float(muestra["Amount"].values[0])
                time_val = float(muestra["Time"].values[0])
                v_vals = {f"V{i}": float(muestra[f"V{i}"].values[0]) for i in range(1, 29)}
            else:
                amount_val = 100.0
                time_val = 50000.0
                v_vals = {f"V{i}": 0.0 for i in range(1, 29)}

            col1, col2 = st.columns(2)
            with col1:
                amount = st.number_input("Amount (€)", value=amount_val, min_value=0.0, format="%.2f")
            with col2:
                time_val_input = st.number_input("Time (segundos)", value=time_val, min_value=0.0, format="%.0f")

            st.markdown("**Variables V1–V28** (componentes PCA anonimizadas)")
            cols_v = st.columns(4)
            v_inputs = {}
            for i, vi in enumerate([f"V{j}" for j in range(1, 29)]):
                with cols_v[i % 4]:
                    v_inputs[vi] = st.number_input(vi, value=v_vals[vi], format="%.4f", label_visibility="visible")

            submitted = st.form_submit_button("🔍 Analizar transacción", use_container_width=True)

    with col_result:
        st.markdown("#### Resultado")

        if submitted:
            fila = {"Amount": amount, "Time": time_val_input}
            fila.update(v_inputs)
            X_input = pd.DataFrame([fila])

            prob = pipeline.predict_proba(X_input)[0][1]
            pred = int(prob >= threshold)

            # Gauge de probabilidad
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob * 100, 1),
                number={"suffix": "%", "font": {"size": 40}},
                title={"text": "Probabilidad de fraude", "font": {"size": 16}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#E05C5C" if pred == 1 else "#2ecc71"},
                    "steps": [
                        {"range": [0, threshold * 100], "color": "#f0fff4"},
                        {"range": [threshold * 100, 100], "color": "#fff0f0"},
                    ],
                    "threshold": {
                        "line": {"color": "#333", "width": 3},
                        "thickness": 0.75,
                        "value": threshold * 100
                    }
                }
            ))
            fig_gauge.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

            if pred == 1:
                st.markdown(f"""
                <div class="fraude-alert">
                    🚨 <strong>ALERTA DE FRAUDE</strong><br>
                    Probabilidad: <strong>{prob:.1%}</strong><br>
                    Threshold de corte: {threshold:.2f}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="legitima-ok">
                    ✅ <strong>TRANSACCIÓN LEGÍTIMA</strong><br>
                    Probabilidad de fraude: <strong>{prob:.1%}</strong><br>
                    Threshold de corte: {threshold:.2f}
                </div>
                """, unsafe_allow_html=True)

            if muestra is not None and modo != "Ingresar manualmente":
                clase_real = int(muestra["Class"].values[0])
                clase_real_str = "Fraude" if clase_real == 1 else "Legítima"
                pred_str = "Fraude" if pred == 1 else "Legítima"
                acierto = "✓ Correcto" if clase_real == pred else "✗ Error"
                st.markdown(f"""
                **Verificación con etiqueta real:**  
                Clase real: `{clase_real_str}` | Predicción: `{pred_str}` | {acierto}
                """)
        else:
            st.info("Completá el formulario y presioná **Analizar transacción** para ver el resultado.")

# ═══════════════════════════════════════════════════════════════════════════════
# PÁGINA 3: DASHBOARD DEL MODELO
# ═══════════════════════════════════════════════════════════════════════════════
elif pagina == "📊 Dashboard del modelo":
    st.title("📊 Dashboard del modelo")

    if not modelo_cargado:
        st.error("El modelo no está cargado.")
        st.stop()

    try:
        X_test_dash, y_test_dash = cargar_splits()
        y_all = y_test_dash
    except FileNotFoundError:
        st.warning("data_splits.pkl no encontrado. El dashboard requiere los splits del entrenamiento.")
        st.stop()

    with st.spinner("Calculando métricas sobre el set de test..."):
        y_prob_all = pipeline.predict_proba(X_test_dash)[:, 1]
        y_pred_all = (y_prob_all >= threshold).astype(int)

    # ── Métricas top ──
    st.caption(f"Métricas calculadas sobre el **set de test** ({len(y_all):,} transacciones — datos no vistos durante entrenamiento)")
    st.markdown("### Métricas del modelo (XGBoost)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("AUC-ROC", f"{roc_auc_score(y_all, y_prob_all):.4f}")
    c2.metric("PR-AUC", f"{average_precision_score(y_all, y_prob_all):.4f}")

    rep = classification_report(y_all, y_pred_all, output_dict=True)
    c3.metric("Precision (fraude)", f"{rep['1']['precision']:.4f}")
    c4.metric("Recall (fraude)", f"{rep['1']['recall']:.4f}")
    c5.metric("F1 (fraude)", f"{rep['1']['f1-score']:.4f}")

    st.markdown("---")

    # ── Curvas ROC y PR ──
    col1, col2 = st.columns(2)

    with col1:
        fpr, tpr, _ = roc_curve(y_all, y_prob_all)
        auc_val = roc_auc_score(y_all, y_prob_all)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"XGBoost (AUC={auc_val:.3f})",
                                      line=dict(color="#5B8DB8", width=2)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random",
                                      line=dict(color="gray", dash="dash")))
        fig_roc.update_layout(title="Curva ROC", xaxis_title="False Positive Rate",
                               yaxis_title="True Positive Rate", height=350,
                               legend=dict(x=0.6, y=0.1))
        st.plotly_chart(fig_roc, use_container_width=True)

    with col2:
        prec, rec, _ = precision_recall_curve(y_all, y_prob_all)
        pr_auc_val = average_precision_score(y_all, y_prob_all)
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=rec, y=prec, name=f"XGBoost (AUC={pr_auc_val:.3f})",
                                     line=dict(color="#E05C5C", width=2)))
        fig_pr.update_layout(title="Curva Precision-Recall", xaxis_title="Recall",
                              yaxis_title="Precision", height=350,
                              legend=dict(x=0.6, y=0.9))
        st.plotly_chart(fig_pr, use_container_width=True)

    # ── Matriz de confusión ──
    st.markdown("---")
    col3, col4 = st.columns(2)

    with col3:
        cm = confusion_matrix(y_all, y_pred_all)
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Predicción", y="Real", color="Cantidad"),
            x=["Legítima", "Fraude"],
            y=["Legítima", "Fraude"],
            text_auto=True,
            color_continuous_scale="Blues",
            title=f"Matriz de confusión (threshold={threshold:.2f})"
        )
        fig_cm.update_layout(height=350)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col4:
        # Distribución de probabilidades
        df_probs = pd.DataFrame({"prob": y_prob_all, "clase": y_all.map({0: "Legítima", 1: "Fraude"})})
        fig_dist = px.histogram(
            df_probs, x="prob", color="clase",
            nbins=80, barmode="overlay", opacity=0.65,
            color_discrete_map={"Legítima": "#5B8DB8", "Fraude": "#E05C5C"},
            title="Distribución de probabilidades predichas"
        )
        fig_dist.add_vline(x=threshold, line_dash="dash", line_color="#333",
                           annotation_text=f"Threshold {threshold:.2f}")
        fig_dist.update_layout(height=350, xaxis_title="P(fraude)", yaxis_title="Frecuencia")
        st.plotly_chart(fig_dist, use_container_width=True)

    # ── Feature importance ──
    st.markdown("---")
    st.markdown("### Feature importance")

    xgb_model = pipeline.named_steps["model"]
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    feature_names_clean = [n.replace("scaler__", "").replace("remainder__", "") for n in feature_names]

    importances = pd.Series(xgb_model.feature_importances_, index=feature_names_clean, name="feature_importances_").sort_values()
    top_n = st.slider("Cantidad de variables a mostrar", 5, 30, 15)

    fig_imp = px.bar(
        importances.tail(top_n).reset_index(),
        x="feature_importances_", y="index",
        orientation="h",
        color="feature_importances_",
        color_continuous_scale=["#B0C4D8", "#E05C5C"],
        labels={"feature_importances_": "Importancia", "index": "Variable"},
        title=f"Top {top_n} variables más importantes"
    )
    fig_imp.update_layout(height=450, showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PÁGINA 4: SOBRE EL PROYECTO
# ═══════════════════════════════════════════════════════════════════════════════
elif pagina == "ℹ️ Sobre el proyecto":
    st.title("ℹ️ Sobre el proyecto")

    st.markdown("""
    ## Detección de Fraude Bancario con Machine Learning

    ### Contexto
    El fraude con tarjetas de crédito representa pérdidas de miles de millones de dólares 
    anuales a nivel global. Detectarlo de forma automatizada y precisa es uno de los 
    problemas más relevantes en la industria financiera.

    ### Dataset
    **Credit Card Fraud Detection** — ULB Machine Learning Group (Kaggle)
    - 284,807 transacciones reales de tarjetas europeas (septiembre 2013)
    - Variables V1-V28 obtenidas con PCA para proteger la privacidad
    - Solo 0.17% de transacciones son fraudulentas → **dataset altamente desbalanceado**

    ### Decisiones técnicas clave

    | Decisión | Justificación |
    |----------|--------------|
    | RobustScaler en Amount/Time | Resistente a outliers extremos en Amount |
    | Split estratificado | Mantiene proporción de fraudes en train/test |
    | SMOTE solo en train | Evita data leakage; genera variedad sintética |
    | XGBoost como modelo final | Superior en datos tabulares desbalanceados |
    | Threshold optimizado | Maximiza F1; prioriza recall sobre precision |
    | PR-AUC como métrica principal | Más informativa que AUC-ROC con desbalance |

    ### Por qué Recall > Precision en este contexto
    - **Falso negativo** (fraude no detectado) → pérdida económica directa
    - **Falso positivo** (alerta innecesaria) → molestia al cliente, recuperable
    - El modelo prioriza detectar más fraudes aunque genere más alertas

    ### Stack tecnológico
    `Python` · `Pandas` · `scikit-learn` · `XGBoost` · `imbalanced-learn` · `Streamlit` · `Plotly`

    ### Estructura del repositorio
    ```
    fraude-bancario/
    ├── data/
    │   └── creditcard.csv
    ├── notebooks/
    │   ├── 01_eda_fraude_bancario.ipynb
    │   ├── 02_preprocesamiento_fraude.ipynb
    │   └── 03_modelos_fraude.ipynb
    ├── app/
    │   └── app.py
    ├── modelo_final.pkl
    ├── requirements.txt
    └── README.md
    ```
    """)
