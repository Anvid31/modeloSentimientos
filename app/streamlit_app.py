"""
Dashboard Streamlit — Análisis de Sentimiento con RoBERTuito

Uso:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Ruta al paquete src ───────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEVICE, MODEL_NAME
from src.models import SentimentClassifier
from src.preprocessor import TweetPreprocessor

# ── Constantes ────────────────────────────────────────────────────────────────
LABELS      = ["POS", "NEG", "NEU"]
COLORS      = {"POS": "#2ecc71", "NEG": "#e74c3c", "NEU": "#3498db"}
EMOJI_LABEL = {"POS": "😊 Positivo", "NEG": "😠 Negativo", "NEU": "😐 Neutro"}

# ── Configuración de página ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentimiento ES",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Carga del modelo (una sola vez por sesión) ────────────────────────────────
@st.cache_resource(show_spinner="Cargando modelo RoBERTuito…")
def load_model() -> SentimentClassifier:
    return SentimentClassifier.load(model_name=MODEL_NAME)


@st.cache_resource
def load_preprocessor(keep_emojis: bool = True) -> TweetPreprocessor:
    return TweetPreprocessor(keep_emojis=keep_emojis)


# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history: list[dict] = []


def add_to_history(text: str, text_clean: str, result: dict) -> None:
    st.session_state.history.append({
        "texto":      text[:120] + ("…" if len(text) > 120 else ""),
        "texto_limpio": text_clean[:120] + ("…" if len(text_clean) > 120 else ""),
        "etiqueta":   result["label"],
        "confianza":  result["score"],
        "prob_pos":   result["probabilities"].get("POS", 0),
        "prob_neg":   result["probabilities"].get("NEG", 0),
        "prob_neu":   result["probabilities"].get("NEU", 0),
    })


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 Sentimiento ES")
    st.caption(f"Modelo: `{MODEL_NAME}`")
    st.caption(f"Dispositivo: `{DEVICE}`")
    st.divider()

    keep_emojis = st.toggle("Conservar emojis", value=True,
                             help="Recomendado: RoBERTuito fue entrenado con emojis")
    st.divider()

    if st.button("🗑 Limpiar historial", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    st.markdown("---")
    st.markdown(
        "**Etiquetas**\n"
        "- 🟢 **POS** — Positivo\n"
        "- 🔴 **NEG** — Negativo\n"
        "- 🔵 **NEU** — Neutro"
    )

# ── Carga de recursos ─────────────────────────────────────────────────────────
classifier  = load_model()
preprocessor = load_preprocessor(keep_emojis=keep_emojis)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_individual, tab_lote, tab_historial = st.tabs(
    ["✏️ Predicción Individual", "📋 Análisis por Lote", "📊 Historial"]
)


# ── TAB 1: Predicción individual ──────────────────────────────────────────────
with tab_individual:
    st.header("Predicción Individual")
    st.caption("Escribe o pega un tweet en español para clasificar su sentimiento.")

    col_input, col_result = st.columns([3, 2], gap="large")

    with col_input:
        text_input = st.text_area(
            "Tweet",
            placeholder="Ej: ¡Qué chimba de día tan bacano! 🔥",
            height=140,
            label_visibility="collapsed",
        )
        predict_btn = st.button("Analizar sentimiento", type="primary", use_container_width=True)

    with col_result:
        if predict_btn and text_input.strip():
            with st.spinner("Clasificando…"):
                clean = preprocessor.clean(text_input)
                result = classifier.predict(clean)
                add_to_history(text_input, clean, result)

            lbl  = result["label"]
            scr  = result["score"]
            prob = result["probabilities"]

            # Etiqueta principal
            st.markdown(
                f"<div style='text-align:center; padding:16px; border-radius:12px;"
                f"background-color:{COLORS[lbl]}22; border:2px solid {COLORS[lbl]}'>"
                f"<h2 style='color:{COLORS[lbl]};margin:0'>{EMOJI_LABEL[lbl]}</h2>"
                f"<p style='margin:4px 0 0 0; color:#666'>confianza {scr:.1%}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

            # Barras de probabilidad
            st.markdown("**Distribución de probabilidades:**")
            for lbl_k in LABELS:
                v = prob.get(lbl_k, 0)
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:8px;margin:4px 0'>"
                    f"<span style='width:40px;font-weight:bold;color:{COLORS[lbl_k]}'>{lbl_k}</span>"
                    f"<div style='flex:1;background:#eee;border-radius:4px;height:18px'>"
                    f"<div style='width:{v*100:.1f}%;background:{COLORS[lbl_k]};"
                    f"border-radius:4px;height:18px'></div></div>"
                    f"<span style='width:46px;text-align:right'>{v:.3f}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            # Texto preprocesado
            with st.expander("Ver texto preprocesado"):
                st.code(clean)

        elif predict_btn:
            st.warning("Ingresa algún texto para analizar.")


# ── TAB 2: Análisis por lote ──────────────────────────────────────────────────
with tab_lote:
    st.header("Análisis por Lote")
    st.caption("Un tweet por línea, o sube un CSV con columna `text`.")

    upload_col, manual_col = st.columns(2, gap="large")

    with upload_col:
        uploaded = st.file_uploader("Subir CSV", type=["csv"],
                                     help="El archivo debe tener columna 'text'")
        if uploaded:
            try:
                df_up = pd.read_csv(uploaded)
                if "text" not in df_up.columns:
                    st.error(f"El CSV no tiene columna 'text'. Columnas: {list(df_up.columns)}")
                    df_up = None
                else:
                    st.success(f"{len(df_up)} filas cargadas.")
            except Exception as exc:
                st.error(f"Error al leer el CSV: {exc}")
                df_up = None
        else:
            df_up = None

    with manual_col:
        bulk_text = st.text_area(
            "O escribe un tweet por línea",
            height=180,
            placeholder="El café colombiano es increíble ☕\nQué mamera el trancón...\nHoy es martes",
        )

    run_batch = st.button("Analizar lote", type="primary")

    if run_batch:
        # Reunir textos
        if df_up is not None:
            texts_batch = df_up["text"].dropna().tolist()
        elif bulk_text.strip():
            texts_batch = [t.strip() for t in bulk_text.strip().splitlines() if t.strip()]
        else:
            texts_batch = []

        if not texts_batch:
            st.warning("No hay textos para analizar.")
        elif len(texts_batch) > 200:
            st.error("Máximo 200 textos por lote desde la app (usa la API para lotes grandes).")
        else:
            with st.spinner(f"Clasificando {len(texts_batch)} textos…"):
                clean_batch = [preprocessor.clean(t) for t in texts_batch]
                results_batch = classifier.predict_batch(clean_batch)
                for t, tc, r in zip(texts_batch, clean_batch, results_batch):
                    add_to_history(t, tc, r)

            df_batch = pd.DataFrame([
                {
                    "texto":     t[:100],
                    "etiqueta":  r["label"],
                    "confianza": r["score"],
                    "POS": r["probabilities"].get("POS", 0),
                    "NEG": r["probabilities"].get("NEG", 0),
                    "NEU": r["probabilities"].get("NEU", 0),
                }
                for t, r in zip(texts_batch, results_batch)
            ])

            # Resumen
            counts = df_batch["etiqueta"].value_counts().reindex(LABELS, fill_value=0)
            c1, c2, c3 = st.columns(3)
            c1.metric("🟢 POS", counts.get("POS", 0))
            c2.metric("🔴 NEG", counts.get("NEG", 0))
            c3.metric("🔵 NEU", counts.get("NEU", 0))

            # Gráfica de distribución
            fig_pie = px.pie(
                values=counts.values,
                names=counts.index,
                color=counts.index,
                color_discrete_map=COLORS,
                title="Distribución del lote",
                hole=0.4,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig_pie, use_container_width=True)

            # Tabla de resultados
            st.dataframe(
                df_batch.style.map(
                    lambda v: f"color:{COLORS.get(v, 'black')};font-weight:bold",
                    subset=["etiqueta"],
                ).format({"confianza": "{:.3f}", "POS": "{:.3f}", "NEG": "{:.3f}", "NEU": "{:.3f}"}),
                use_container_width=True,
                height=360,
            )

            # Descarga
            st.download_button(
                "⬇ Descargar resultados CSV",
                data=df_batch.to_csv(index=False).encode("utf-8"),
                file_name="resultados_sentimiento.csv",
                mime="text/csv",
            )


# ── TAB 3: Historial ─────────────────────────────────────────────────────────
with tab_historial:
    st.header("Historial de Predicciones")

    if not st.session_state.history:
        st.info("Aún no hay predicciones. Usa las pestañas anteriores para analizar textos.")
    else:
        df_hist = pd.DataFrame(st.session_state.history)
        total = len(df_hist)
        counts_h = df_hist["etiqueta"].value_counts().reindex(LABELS, fill_value=0)

        # Métricas de resumen
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Total analizados", total)
        h2.metric("🟢 POS", counts_h.get("POS", 0))
        h3.metric("🔴 NEG", counts_h.get("NEG", 0))
        h4.metric("🔵 NEU", counts_h.get("NEU", 0))

        st.divider()
        col_charts1, col_charts2 = st.columns(2, gap="large")

        with col_charts1:
            # Dona con distribución acumulada
            fig_dona = px.pie(
                values=counts_h.values,
                names=counts_h.index,
                color=counts_h.index,
                color_discrete_map=COLORS,
                title="Distribución acumulada",
                hole=0.45,
            )
            fig_dona.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig_dona, use_container_width=True)

        with col_charts2:
            # Distribución de confianza por clase (box)
            fig_box = px.box(
                df_hist,
                x="etiqueta",
                y="confianza",
                color="etiqueta",
                color_discrete_map=COLORS,
                category_orders={"etiqueta": LABELS},
                title="Confianza por clase",
                points="all",
            )
            fig_box.update_layout(showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True)

        # Evolución temporal (índice como proxy de tiempo)
        if total >= 5:
            df_hist_idx = df_hist.copy()
            df_hist_idx["#"] = range(1, total + 1)
            fig_time = go.Figure()
            for lbl in LABELS:
                sub = df_hist_idx[df_hist_idx["etiqueta"] == lbl]
                fig_time.add_trace(go.Scatter(
                    x=sub["#"], y=sub["confianza"],
                    mode="markers",
                    name=lbl,
                    marker=dict(color=COLORS[lbl], size=7, opacity=0.8),
                ))
            fig_time.update_layout(
                title="Evolución de predicciones (orden de entrada)",
                xaxis_title="# Predicción",
                yaxis_title="Confianza",
                yaxis_range=[0, 1.05],
                legend_title="Etiqueta",
            )
            st.plotly_chart(fig_time, use_container_width=True)

        # Tabla del historial
        st.subheader("Detalle")
        st.dataframe(
            df_hist[["texto", "etiqueta", "confianza", "prob_pos", "prob_neg", "prob_neu"]]
            .style.map(
                lambda v: f"color:{COLORS.get(v, 'black')};font-weight:bold",
                subset=["etiqueta"],
            ).format({
                "confianza": "{:.3f}",
                "prob_pos":  "{:.3f}",
                "prob_neg":  "{:.3f}",
                "prob_neu":  "{:.3f}",
            }),
            use_container_width=True,
            height=400,
        )
