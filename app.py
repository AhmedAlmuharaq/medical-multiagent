import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import os
import base64
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")
import sys
sys.path.insert(0, str(Path(__file__).parent))

def get_image_base64(image_path):
    try:
        with open(image_path, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        return f'<img src="data:image/png;base64,{data}" style="width:100%;border-radius:12px;margin-bottom:1rem">'
    except:
        return ""

from orchestrator import MedicalOrchestrator
from agents.agent1_data import run_data_agent
from agents.agent2_predict import run_predict_agent
from agents.agent5_alert import run_alert_agent
from agents.agent6_shap import run_shap_agent, get_shap_plot_data

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="MediAI — Diabetes Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CSS — Light Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background-color: #F8FAFC;
    color: #0F172A;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 3rem 2.5rem; max-width: 1400px; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E2E8F0;
    box-shadow: 2px 0 12px rgba(0,0,0,0.04);
}
section[data-testid="stSidebar"] > div { padding: 0 !important; }

/* sidebar radio as nav */
section[data-testid="stSidebar"] .stRadio > div { gap: 2px !important; }
section[data-testid="stSidebar"] .stRadio > div > label {
    background: transparent;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1rem;
    cursor: pointer;
    color: #64748B !important;
    font-size: 0.85rem;
    font-weight: 500;
    transition: all 0.15s ease;
    width: 100%;
}
section[data-testid="stSidebar"] .stRadio > div > label:hover {
    background: #EFF6FF;
    color: #2563EB !important;
}
section[data-testid="stSidebar"] .stRadio > div > label[data-checked="true"] {
    background: #EFF6FF;
    color: #2563EB !important;
    font-weight: 600;
    border-left: 3px solid #2563EB;
}

/* sidebar inputs */
section[data-testid="stSidebar"] input[type="number"] {
    background: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 8px !important;
    color: #0F172A !important;
    font-size: 0.82rem !important;
    font-family: 'JetBrains Mono', monospace !important;
}
section[data-testid="stSidebar"] input[type="number"]:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.1) !important;
}
section[data-testid="stSidebar"] label {
    color: #475569 !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

/* ── Cards ── */
.card {
    background: #FFFFFF;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04), 0 4px 12px rgba(0,0,0,0.03);
    transition: box-shadow 0.2s ease;
}
.card:hover { box-shadow: 0 2px 8px rgba(0,0,0,0.06), 0 8px 24px rgba(0,0,0,0.05); }
.card-blue   { border-top: 3px solid #2563EB; }
.card-green  { border-top: 3px solid #16A34A; }
.card-red    { border-top: 3px solid #DC2626; }
.card-yellow { border-top: 3px solid #D97706; }

/* ── Metric cards ── */
.metric-box {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.2rem 1.3rem;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
    transition: transform 0.15s, box-shadow 0.15s;
}
.metric-box:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 16px rgba(0,0,0,0.08);
}
.metric-val {
    font-size: 1.9rem;
    font-weight: 800;
    color: #2563EB;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.1;
}
.metric-val-green  { color: #16A34A !important; }
.metric-val-red    { color: #DC2626 !important; }
.metric-val-orange { color: #D97706 !important; }
.metric-lbl {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94A3B8;
    margin-top: 0.25rem;
}
.metric-sub { font-size: 0.75rem; color: #CBD5E1; margin-top: 0.15rem; }

/* ── Page header ── */
.page-hdr {
    padding-bottom: 1.2rem;
    margin-bottom: 1.6rem;
    border-bottom: 2px solid #EFF6FF;
}
.page-hdr h1 {
    font-size: 1.7rem;
    font-weight: 800;
    color: #0F172A;
    margin: 0 0 0.2rem 0;
}
.page-hdr p { font-size: 0.83rem; color: #94A3B8; margin: 0; }

/* ── Section title ── */
.sec-title {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #2563EB;
    margin-bottom: 0.75rem;
}

/* ── Divider ── */
.hr { height: 1px; background: #F1F5F9; margin: 1.2rem 0; }

/* ── Badges ── */
.badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.badge-critical { background: #FEE2E2; color: #DC2626; }
.badge-high     { background: #FEF3C7; color: #D97706; }
.badge-medium   { background: #FEF9C3; color: #CA8A04; }
.badge-low      { background: #DCFCE7; color: #16A34A; }

/* ── Alert rows ── */
.alert-row {
    display: flex;
    align-items: flex-start;
    gap: 0.6rem;
    padding: 0.6rem 0.85rem;
    border-radius: 8px;
    margin-bottom: 0.35rem;
    font-size: 0.81rem;
    line-height: 1.4;
    border-left: 3px solid;
}
.alert-danger  { background: #FFF1F2; border-color: #DC2626; color: #7F1D1D; }
.alert-warn    { background: #FFFBEB; border-color: #D97706; color: #78350F; }
.alert-info    { background: #EFF6FF; border-color: #2563EB; color: #1E3A8A; }
.alert-success { background: #F0FDF4; border-color: #16A34A; color: #14532D; }

/* ── Tech tags ── */
.tech-tag {
    display: inline-block;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 6px;
    padding: 0.22rem 0.6rem;
    font-size: 0.7rem;
    font-weight: 600;
    color: #2563EB;
    margin: 0.15rem 0.15rem 0.15rem 0;
}

/* ── Agent cards ── */
.agent-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1rem 1.2rem 1rem 1.4rem;
    margin-bottom: 0.7rem;
    border-left: 4px solid #2563EB;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.agent-card h4 { font-size: 0.9rem; font-weight: 700; color: #0F172A; margin: 0 0 0.3rem 0; }
.agent-card p  { font-size: 0.79rem; color: #64748B; margin: 0; line-height: 1.55; }

/* ── Chat ── */
.chat-user {
    background: #2563EB;
    color: #FFFFFF;
    border-radius: 16px 16px 4px 16px;
    padding: 0.7rem 1rem;
    margin: 0.4rem 0 0.4rem auto;
    font-size: 0.84rem;
    max-width: 82%;
    width: fit-content;
    margin-left: auto;
    line-height: 1.5;
}
.chat-bot {
    background: #FFFFFF;
    color: #0F172A;
    border: 1px solid #E2E8F0;
    border-radius: 16px 16px 16px 4px;
    padding: 0.7rem 1rem;
    margin: 0.4rem 0;
    font-size: 0.84rem;
    max-width: 82%;
    line-height: 1.5;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

/* ── Profile ── */
.profile-wrap {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 20px;
    padding: 2.2rem 1.8rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.06);
    border-top: 4px solid #2563EB;
}
.avatar {
    width: 88px; height: 88px;
    background: linear-gradient(135deg, #2563EB, #1D4ED8);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 2.2rem;
    margin: 0 auto 1rem auto;
    box-shadow: 0 6px 18px rgba(37,99,235,0.25);
}
.p-name { font-size: 1.35rem; font-weight: 800; color: #0F172A; }
.p-role { font-size: 0.82rem; font-weight: 600; color: #2563EB; text-transform: uppercase; letter-spacing: 0.07em; margin-top: 0.2rem; }
.p-uni  { font-size: 0.78rem; color: #94A3B8; margin-top: 0.15rem; }

/* ── Arch box ── */
.arch-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    color: #475569;
    line-height: 1.75;
    white-space: pre;
    overflow-x: auto;
}
.arch-box .b { color: #2563EB; font-weight: 700; }
.arch-box .g { color: #16A34A; font-weight: 600; }
.arch-box .o { color: #D97706; font-weight: 600; }

/* ── Buttons ── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB, #1D4ED8) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.84rem !important;
    padding: 0.55rem 1.3rem !important;
    box-shadow: 0 2px 8px rgba(37,99,235,0.3) !important;
    transition: all 0.15s ease !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(37,99,235,0.4) !important;
}
.stButton > button:not([kind="primary"]) {
    background: #FFFFFF !important;
    color: #2563EB !important;
    border: 1.5px solid #BFDBFE !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    transition: all 0.15s ease !important;
}
.stButton > button:not([kind="primary"]):hover {
    background: #EFF6FF !important;
    border-color: #2563EB !important;
}

/* ── Inputs ── */
.stTextInput input, .stTextArea textarea {
    background: #FFFFFF !important;
    border: 1.5px solid #E2E8F0 !important;
    border-radius: 10px !important;
    color: #0F172A !important;
    font-size: 0.84rem !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.12) !important;
}
.stTextInput label, .stTextArea label { color: #475569 !important; font-size: 0.78rem !important; font-weight: 600 !important; }

/* ── Selectbox ── */
.stSelectbox select {
    background: #FFFFFF !important;
    border: 1.5px solid #E2E8F0 !important;
    border-radius: 8px !important;
    color: #0F172A !important;
}

/* ── Dataframe ── */
.stDataFrame { border-radius: 10px; overflow: hidden; border: 1px solid #E2E8F0; }

/* ── Spinner ── */
.stSpinner > div { color: #2563EB !important; }

/* ── Expander ── */
.streamlit-expanderHeader {
    background: #F8FAFC !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 8px !important;
    color: #475569 !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #F8FAFC; }
::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #94A3B8; }

/* ── Info row ── */
.info-row {
    display: flex; justify-content: space-between;
    padding: 0.55rem 0;
    border-bottom: 1px solid #F1F5F9;
    font-size: 0.8rem;
}
.info-row:last-child { border-bottom: none; }
.info-key   { color: #94A3B8; font-weight: 600; text-transform: uppercase; font-size: 0.7rem; letter-spacing: 0.05em; }
.info-value { color: #0F172A; font-weight: 500; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; }

/* ── Status pill ── */
.status-pill {
    display: inline-flex; align-items: center; gap: 0.35rem;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;
}
.pill-green { background: #DCFCE7; color: #16A34A; }
.pill-blue  { background: #DBEAFE; color: #2563EB; }
.pill-red   { background: #FEE2E2; color: #DC2626; }

/* ── Timeline ── */
.timeline-item {
    display: flex; gap: 1.2rem; margin-bottom: 1.4rem;
}
.tl-dot {
    flex-shrink: 0;
    width: 36px; height: 36px;
    background: #EFF6FF;
    border: 2px solid #2563EB;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.9rem;
    position: relative;
}
.tl-dot::after {
    content: '';
    position: absolute;
    top: 100%; left: 50%;
    transform: translateX(-50%);
    width: 2px; height: 1.4rem;
    background: #E2E8F0;
}
.tl-item:last-child .tl-dot::after { display: none; }
.tl-body { padding-top: 0.3rem; }
.tl-title { font-size: 0.88rem; font-weight: 700; color: #0F172A; margin-bottom: 0.2rem; }
.tl-desc  { font-size: 0.78rem; color: #64748B; line-height: 1.55; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────
for k, v in [('orchestrator', None), ('chat_history', []),
             ('last_prediction', None), ('last_patient', None),
             ('last_alert', None), ('shap_result', None), ('shap_plot', None),
             ('dataset', None)]:
    if k not in st.session_state:
        st.session_state[k] = v

if st.session_state.orchestrator is None:
    st.session_state.orchestrator = MedicalOrchestrator()

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def light_plotly(fig, height=360):
    fig.update_layout(
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#F8FAFC',
        font=dict(color='#475569', family='Inter', size=11),
        margin=dict(l=10, r=10, t=40, b=10),
        height=height,
        title_font=dict(color='#0F172A', size=13, family='Inter'),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#64748B', size=10)),
        xaxis=dict(gridcolor='#F1F5F9', linecolor='#E2E8F0', tickfont=dict(color='#94A3B8', size=10)),
        yaxis=dict(gridcolor='#F1F5F9', linecolor='#E2E8F0', tickfont=dict(color='#94A3B8', size=10)),
    )
    return fig

def mbox(value, label, sub='', color='blue'):
    color_map = {'blue':'#2563EB','green':'#16A34A','red':'#DC2626','orange':'#D97706'}
    c = color_map.get(color, '#2563EB')
    s = f'<div class="metric-sub">{sub}</div>' if sub else ''
    return f"""<div class="metric-box">
        <div class="metric-val" style="color:{c}">{value}</div>
        <div class="metric-lbl">{label}</div>{s}
    </div>"""

def alert_row(text, level='info'):
    icons = {'danger':'🔴','warn':'🟡','info':'🔵','success':'🟢'}
    return f'<div class="alert-row alert-{level}">{icons[level]} {text}</div>'

def risk_badge(r):
    m = {'Critical':'badge-critical','High':'badge-high','Medium':'badge-medium','Low':'badge-low'}
    return f'<span class="badge {m.get(r,"badge-low")}">{r}</span>'

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    # Logo
    st.markdown("""
    <div style="padding:1.4rem 1.2rem 1rem;border-bottom:1px solid #F1F5F9">
        <div style="display:flex;align-items:center;gap:0.75rem">
            <div style="width:42px;height:42px;background:linear-gradient(135deg,#2563EB,#1D4ED8);
                        border-radius:12px;display:flex;align-items:center;justify-content:center;
                        font-size:1.3rem;box-shadow:0 4px 10px rgba(37,99,235,0.3)">🩺</div>
            <div>
                <div style="font-size:1.1rem;font-weight:800;color:#0F172A;letter-spacing:-0.02em">MediAI</div>
                <div style="font-size:0.62rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.07em;font-weight:600">Diabetes Intelligence</div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    # Nav
    st.markdown('<div style="padding:0.9rem 1.2rem 0.4rem"><div class="sec-title">Navigation</div></div>', unsafe_allow_html=True)
    with st.container():
        st.markdown('<div style="padding:0 0.6rem">', unsafe_allow_html=True)
        page = st.radio("nav", [
            "🏠  Dashboard", "📊  SHAP Analysis", "📚  Medical RAG",
            "💬  AI Chat",   "📈  Dataset",       "ℹ️   Project Info", "👤  About"
        ], label_visibility="collapsed")
        page = page.split("  ", 1)[1].strip()
        st.markdown('</div>', unsafe_allow_html=True)

    # Patient inputs
    st.markdown('<div style="padding:0.9rem 1.2rem 0.4rem;border-top:1px solid #F1F5F9;margin-top:0.4rem"><div class="sec-title">Patient Parameters</div></div>', unsafe_allow_html=True)

    with st.container():
        pregnancies    = st.number_input("Pregnancies",           0,   20,   2)
        glucose        = st.number_input("Glucose (mg/dL)",       0,  300, 120)
        blood_pressure = st.number_input("Blood Pressure (mmHg)", 0,  150,  70)
        skin_thickness = st.number_input("Skin Thickness (mm)",   0,  100,  20)
        insulin        = st.number_input("Insulin (µU/ml)",       0,  900,  80)
        bmi            = st.number_input("BMI",                 0.0, 70.0, 25.0)
        dpf            = st.number_input("Diabetes Pedigree",   0.0,  3.0,  0.5)
        age            = st.number_input("Age (years)",           1,  120,  35)

    patient_data = {
        'Pregnancies': pregnancies, 'Glucose': glucose,
        'BloodPressure': blood_pressure, 'SkinThickness': skin_thickness,
        'Insulin': insulin, 'BMI': bmi,
        'DiabetesPedigreeFunction': dpf, 'Age': age,
    }

    # API status
    has_key = bool(os.getenv("MISTRAL_API_KEY"))
    pill_cls = "pill-green" if has_key else "pill-red"
    pill_txt = "Mistral Connected" if has_key else "No API Key"
    st.markdown(f"""
    <div style="padding:0.8rem 1.2rem;border-top:1px solid #F1F5F9;margin-top:0.5rem;text-align:center">
        <span class="status-pill {pill_cls}">
            {'●' if has_key else '○'} {pill_txt}
        </span>
    </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════════════════
if page == "Dashboard":
    banner_html = get_image_base64(r"C:\Users\VICTUS\medical_multiagent\assets\banner.png")
    if banner_html:
        st.markdown(banner_html, unsafe_allow_html=True)

    st.markdown("""
    <div class="page-hdr">
        <h1>🏠 Diabetes Risk Dashboard</h1>
        <p>Real-time XGBoost prediction · Clinical alerts · Patient risk assessment</p>
    </div>""", unsafe_allow_html=True)

    # Run button
    col_btn, _ = st.columns([1.5, 5])
    with col_btn:
        run = st.button("⚡  Run Full Analysis", type="primary", use_container_width=True)

    if run:
        with st.spinner("Running prediction pipeline…"):
            pred_result = run_predict_agent(patient_data)
            alert_result = run_alert_agent(pred_result, patient_data)
        st.session_state.last_prediction = pred_result
        st.session_state.last_patient    = patient_data
        st.session_state.last_alert      = alert_result

    if st.session_state.last_prediction:
        pred_result  = st.session_state.last_prediction
        alert_result = st.session_state.last_alert or run_alert_agent(pred_result, st.session_state.last_patient)
        pp    = pred_result.get('patient_prediction') or {}
        prob  = pp.get('probability', 0)
        pred  = pp.get('prediction', 0)
        acc   = pred_result.get('test_accuracy', 0)
        risk  = alert_result.get('risk_level', 'Low')
        immediate = alert_result.get('immediate_action_required', False)

        # ── 4 metric cards ──
        c1, c2, c3, c4 = st.columns(4)
        risk_color = {'Low':'green','Medium':'orange','High':'orange','Critical':'red'}.get(risk,'blue')
        verdict_color = 'red' if pred == 1 else 'green'
        with c1: st.markdown(mbox(f"{prob*100:.1f}%",  "Risk Probability",  "XGBoost score", 'blue'),   unsafe_allow_html=True)
        with c2: st.markdown(mbox("Diabetic" if pred==1 else "Healthy", "Diagnosis", "Model prediction", verdict_color), unsafe_allow_html=True)
        with c3: st.markdown(mbox(f"{acc*100:.1f}%",  "Model Accuracy",    "Test set 80/20", 'green'),  unsafe_allow_html=True)
        with c4: st.markdown(mbox(risk, "Risk Level", alert_result.get('alert_id',''), risk_color), unsafe_allow_html=True)

        st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

        # ── 3 column layout: Gauge | Patient summary | Alerts ──
        col_g, col_p, col_a = st.columns([1.1, 1, 1.2], gap="medium")

        # Gauge
        with col_g:
            st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
            st.markdown('<div class="sec-title">Risk Score Gauge</div>', unsafe_allow_html=True)
            risk_color_hex = {'Low':'#16A34A','Medium':'#D97706','High':'#EA580C','Critical':'#DC2626'}.get(risk,'#2563EB')
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={'suffix':'%','font':{'color':risk_color_hex,'size':32,'family':'JetBrains Mono'}},
                title={'text':'Diabetes Probability','font':{'color':'#64748B','size':12,'family':'Inter'}},
                gauge={
                    'axis':{'range':[0,100],'tickcolor':'#94A3B8','tickfont':{'color':'#94A3B8','size':9}},
                    'bar':{'color':risk_color_hex,'thickness':0.2},
                    'bgcolor':'#F8FAFC',
                    'borderwidth':0,
                    'steps':[
                        {'range':[0,30],'color':'rgba(22,163,74,0.1)'},
                        {'range':[30,60],'color':'rgba(217,119,6,0.1)'},
                        {'range':[60,80],'color':'rgba(234,88,12,0.1)'},
                        {'range':[80,100],'color':'rgba(220,38,38,0.1)'},
                    ],
                    'threshold':{'line':{'color':risk_color_hex,'width':2},'thickness':0.75,'value':prob*100},
                }
            ))
            fig_g.update_layout(paper_bgcolor='#FFFFFF',plot_bgcolor='#FFFFFF',
                                height=240,margin=dict(l=20,r=20,t=30,b=10),
                                font=dict(family='Inter'))
            st.plotly_chart(fig_g, use_container_width=True)
            st.markdown(f'<div style="text-align:center;padding-bottom:0.3rem">{risk_badge(risk)}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Patient summary
        with col_p:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="sec-title">Patient Parameters</div>', unsafe_allow_html=True)
            rows = [
                ("Glucose",     f"{glucose} mg/dL"),
                ("Blood Press", f"{blood_pressure} mmHg"),
                ("BMI",         f"{bmi:.1f} kg/m²"),
                ("Insulin",     f"{insulin} µU/ml"),
                ("Age",         f"{age} years"),
                ("DPF",         f"{dpf:.2f}"),
                ("Pregnancies", str(pregnancies)),
                ("Skin Thick.", f"{skin_thickness} mm"),
            ]
            rows_html = "".join(f'<div class="info-row"><span class="info-key">{k}</span><span class="info-value">{v}</span></div>' for k,v in rows)
            st.markdown(rows_html, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Alerts
        with col_a:
            if immediate:
                st.markdown("""
                <div class="card card-red" style="text-align:center;padding:0.9rem">
                    <div style="font-size:1.5rem">🚨</div>
                    <div style="font-weight:700;color:#DC2626;font-size:0.88rem;margin-top:0.2rem">Immediate Action Required</div>
                    <div style="font-size:0.72rem;color:#94A3B8;margin-top:0.15rem">Consult a physician immediately</div>
                </div>""", unsafe_allow_html=True)

            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="sec-title">Clinical Alerts</div>', unsafe_allow_html=True)
            alerts = alert_result.get('alerts_list', [])
            html_alerts = ""
            for a in alerts:
                lvl = ('danger' if any(w in a.upper() for w in ['CRITICAL','SEVERE','EMERGENCY'])
                       else 'warn' if any(w in a.upper() for w in ['HIGH','ELEVATED','OBESITY','STAGE','MULTIPLE'])
                       else 'info')
                html_alerts += alert_row(a, lvl)
            st.markdown(f'<div style="max-height:180px;overflow-y:auto">{html_alerts}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            tests = alert_result.get('recommended_tests', [])
            if tests:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="sec-title">Recommended Tests</div>', unsafe_allow_html=True)
                for t in tests[:6]:
                    st.markdown(alert_row(t, 'success'), unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card" style="text-align:center;padding:3.5rem 2rem">
            <div style="font-size:3.5rem;margin-bottom:1rem">🩺</div>
            <div style="font-size:1.1rem;font-weight:700;color:#0F172A;margin-bottom:0.4rem">Ready to Analyze</div>
            <div style="font-size:0.84rem;color:#94A3B8">
                Set patient parameters in the sidebar, then click
                <strong style="color:#2563EB">Run Full Analysis</strong>
            </div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# PAGE 2 — SHAP ANALYSIS
# ══════════════════════════════════════════════════════════
elif page == "SHAP Analysis":
    st.markdown("""
    <div class="page-hdr">
        <h1>📊 SHAP Explainability</h1>
        <p>Feature importance · Patient-level waterfall · K-Means risk clustering</p>
    </div>""", unsafe_allow_html=True)

    col_btn, _ = st.columns([2, 5])
    with col_btn:
        if st.button("🔬  Compute SHAP + Clusters", type="primary", use_container_width=True):
            with st.spinner("Computing SHAP values and K-Means clusters…"):
                shap_result = run_shap_agent(st.session_state.last_patient)
                plot_data   = get_shap_plot_data()
            st.session_state.shap_result = shap_result
            st.session_state.shap_plot   = plot_data

    if st.session_state.shap_result:
        sr = st.session_state.shap_result
        pd_data = st.session_state.shap_plot
        feat_imp = sr.get('feature_importance', {})

        # Cluster badge
        cluster = sr.get('cluster_label')
        if cluster is not None:
            cn = {0:"Low Risk Group",1:"Medium Risk Group",2:"High Risk Group"}.get(cluster,f"Cluster {cluster}")
            cc = {0:"pill-green",1:"pill-blue",2:"pill-red"}.get(cluster,"pill-blue")
            st.markdown(f'<div style="margin-bottom:1rem"><span class="status-pill {cc}">● Patient Cluster: {cn}</span></div>', unsafe_allow_html=True)

        # Side-by-side charts
        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
            st.markdown('<div class="sec-title">Feature Importance — Mean |SHAP|</div>', unsafe_allow_html=True)
            if feat_imp:
                srt = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)
                feats, vals = [x[0] for x in srt], [x[1] for x in srt]
                fig_bar = go.Figure(go.Bar(
                    x=vals, y=feats, orientation='h',
                    marker=dict(
                        color=vals,
                        colorscale=[[0,'#DBEAFE'],[0.5,'#60A5FA'],[1,'#2563EB']],
                        line=dict(width=0),
                    ),
                    text=[f"{v:.3f}" for v in vals],
                    textposition='outside',
                    textfont=dict(color='#94A3B8', size=10),
                ))
                light_plotly(fig_bar, 370)
                fig_bar.update_layout(yaxis=dict(autorange='reversed'))
                fig_bar.update_xaxes(title_text="Mean |SHAP| value", title_font=dict(color='#94A3B8', size=10))
                st.plotly_chart(fig_bar, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="card card-blue">', unsafe_allow_html=True)
            st.markdown('<div class="sec-title">Patient SHAP Waterfall</div>', unsafe_allow_html=True)
            p_shap = sr.get('patient_shap_values')
            if p_shap and st.session_state.last_patient:
                fn   = sr['feature_names']
                base = sr.get('shap_base_value', 0)
                df_s = pd.DataFrame({'Feature': fn, 'SHAP': p_shap})
                df_s = df_s.reindex(df_s['SHAP'].abs().sort_values(ascending=False).index)
                colors = ['#DC2626' if v > 0 else '#2563EB' for v in df_s['SHAP']]
                fig_wf = go.Figure(go.Bar(
                    x=df_s['SHAP'], y=df_s['Feature'], orientation='h',
                    marker=dict(color=colors, line=dict(width=0)),
                    text=[f"{v:+.3f}" for v in df_s['SHAP']],
                    textposition='outside',
                    textfont=dict(color='#94A3B8', size=10),
                ))
                light_plotly(fig_wf, 370)
                fig_wf.update_layout(
                    title=f"Base value: {base:.3f}",
                    yaxis=dict(autorange='reversed'),
                )
                fig_wf.update_xaxes(title_text="SHAP impact", title_font=dict(color='#94A3B8', size=10))
                st.plotly_chart(fig_wf, use_container_width=True)
            else:
                st.markdown('<div style="text-align:center;padding:2rem;color:#94A3B8;font-size:0.83rem">Run a prediction first to see patient-level SHAP values</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Dependency scatter
        if pd_data and 'scatter_data' in pd_data:
            scatter = pd_data['scatter_data']
            sv = scatter.get('shap_values', [])
            fv = scatter.get('feature_values', [])
            fn = scatter.get('feature_name', 'Feature')
            if sv and fv:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown(f'<div class="sec-title">Dependency Plot — {fn}</div>', unsafe_allow_html=True)
                fig_sc = go.Figure(go.Scatter(
                    x=fv, y=sv, mode='markers',
                    marker=dict(
                        color=sv, colorscale='RdBu_r', size=5,
                        opacity=0.65, line=dict(width=0),
                        colorbar=dict(title='SHAP', tickfont=dict(color='#94A3B8', size=9)),
                    )
                ))
                light_plotly(fig_sc, 300)
                fig_sc.update_xaxes(title_text=fn, title_font=dict(color='#94A3B8', size=11))
                fig_sc.update_yaxes(title_text='SHAP value', title_font=dict(color='#94A3B8', size=11))
                st.plotly_chart(fig_sc, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="card" style="text-align:center;padding:3rem;color:#94A3B8">Click <strong style="color:#2563EB">Compute SHAP + Clusters</strong> to generate analysis</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# PAGE 3 — MEDICAL RAG
# ══════════════════════════════════════════════════════════
elif page == "Medical RAG":
    st.markdown("""
    <div class="page-hdr">
        <h1>📚 Medical Knowledge Base</h1>
        <p>FAISS semantic search · Retrieval-Augmented Generation · Mistral LLM answers</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="card" style="background:#EFF6FF;border:1px solid #BFDBFE">
        <div style="font-size:0.81rem;color:#1E40AF;line-height:1.65">
            Ask any clinical question. The system performs semantic search over the FAISS index
            (built-in diabetes corpus + any PDFs in <code style="font-size:0.74rem;background:#DBEAFE;padding:0.1rem 0.4rem;border-radius:4px">knowledge_base/</code>)
            and synthesizes a grounded answer using <strong>Mistral LLM</strong>.
        </div>
    </div>""", unsafe_allow_html=True)

    # Quick-query buttons
    st.markdown('<div class="sec-title" style="margin-top:1rem">Quick Queries</div>', unsafe_allow_html=True)
    examples = [
        "What are the risk factors for type 2 diabetes?",
        "How is BMI linked to insulin resistance?",
        "What tests diagnose prediabetes?",
        "What lifestyle changes reduce diabetes risk?",
        "Explain the Diabetes Pedigree Function",
        "What are normal fasting glucose levels?",
    ]
    selected = None
    qc = st.columns(3)
    for i, q in enumerate(examples):
        with qc[i % 3]:
            if st.button(q, key=f"rq{i}", use_container_width=True):
                selected = q

    rag_query = st.text_input(
        "Your question",
        value=selected or "",
        placeholder="e.g., What are the complications of uncontrolled diabetes?",
    )

    col_srch, _ = st.columns([1.5, 5])
    with col_srch:
        search_btn = st.button("🔍  Search", type="primary", use_container_width=True)

    if search_btn and rag_query:
        with st.spinner("Searching knowledge base…"):
            from agents.agent3_rag import run_rag_agent
            rag_result = run_rag_agent(rag_query)

        st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card card-green">
            <div class="sec-title">Answer</div>
            <div style="font-size:0.85rem;color:#0F172A;line-height:1.75">{rag_result.get('answer','No answer found')}</div>
        </div>""", unsafe_allow_html=True)

        sources = rag_result.get('source_documents', [])
        if sources:
            with st.expander(f"📄  View source passages ({len(sources)} retrieved)"):
                for i, doc in enumerate(sources[:3]):
                    content = getattr(doc, 'page_content', str(doc))
                    src     = getattr(doc, 'metadata', {}).get('source', 'Built-in knowledge')
                    st.markdown(f"""
                    <div class="card" style="margin-bottom:0.6rem">
                        <div style="font-size:0.68rem;color:#2563EB;font-weight:700;text-transform:uppercase;letter-spacing:0.07em;margin-bottom:0.4rem">Source {i+1} · {src}</div>
                        <div style="font-size:0.79rem;color:#64748B;line-height:1.6">{content[:400]}…</div>
                    </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# PAGE 4 — AI CHAT
# ══════════════════════════════════════════════════════════
elif page == "AI Chat":
    st.markdown("""
    <div class="page-hdr">
        <h1>💬 AI Medical Assistant</h1>
        <p>LangChain Router · Mistral LLM · Multi-agent orchestration with memory</p>
    </div>""", unsafe_allow_html=True)

    # Capabilities
    caps = [
        ("🔮", "Prediction",  "Run XGBoost + alerts"),
        ("📖", "Knowledge",   "FAISS medical Q&A"),
        ("📊", "SHAP",        "Feature importance"),
        ("⚠️", "Risk Alerts", "Clinical thresholds"),
    ]
    cc = st.columns(4)
    for i, (icon, title, desc) in enumerate(caps):
        with cc[i]:
            st.markdown(f"""
            <div class="metric-box" style="text-align:left;padding:0.9rem 1rem">
                <div style="font-size:1.2rem;margin-bottom:0.3rem">{icon}</div>
                <div style="font-size:0.82rem;font-weight:700;color:#0F172A">{title}</div>
                <div style="font-size:0.72rem;color:#94A3B8;margin-top:0.1rem">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # Chat history
    if st.session_state.chat_history:
        st.markdown('<div class="card" style="max-height:380px;overflow-y:auto;padding:1rem">', unsafe_allow_html=True)
        for msg in st.session_state.chat_history[-14:]:
            st.markdown(f'<div class="chat-user">{msg["user"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-bot">🤖 {msg["assistant"]}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Input row
    chat_input = st.text_input(
        "Message",
        placeholder="Ask me anything — e.g., Analyze my patient data and explain the risk factors…",
        label_visibility="collapsed",
    )
    c_send, c_clear, _ = st.columns([1, 1, 6])
    with c_send:
        send_btn = st.button("Send ➤", type="primary", use_container_width=True)
    with c_clear:
        if st.button("Clear history", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.orchestrator.clear_memory()
            st.rerun()

    if send_btn and chat_input:
        with st.spinner("Routing to appropriate agent…"):
            result   = st.session_state.orchestrator.run(chat_input, st.session_state.last_patient)
            response = str(result.get('response', result.get('answer', str(result))))
        st.session_state.chat_history.append({'user': chat_input, 'assistant': response})
        st.rerun()

# ══════════════════════════════════════════════════════════
# PAGE 5 — DATASET
# ══════════════════════════════════════════════════════════
elif page == "Dataset":
    st.markdown("""
    <div class="page-hdr">
        <h1>📈 Pima Diabetes Dataset</h1>
        <p>768 patients · 8 clinical features · Binary classification · UCI Repository</p>
    </div>""", unsafe_allow_html=True)

    col_b, _ = st.columns([2, 5])
    with col_b:
        if st.button("📥  Load Dataset", type="primary", use_container_width=True):
            with st.spinner("Loading and analysing dataset…"):
                st.session_state.dataset = run_data_agent()

    if st.session_state.dataset:
        dr = st.session_state.dataset
        df = dr.get('raw_df')
        if df is not None:
            # Stats row
            c1, c2, c3, c4 = st.columns(4)
            with c1: st.markdown(mbox(len(df),                    "Total Patients",  "Pima Indian women", 'blue'),   unsafe_allow_html=True)
            with c2: st.markdown(mbox(int(df['Outcome'].sum()),   "Diabetic Cases",  f"{df['Outcome'].mean()*100:.1f}% prevalence", 'red'),   unsafe_allow_html=True)
            with c3: st.markdown(mbox(int((df['Outcome']==0).sum()),"Non-Diabetic",  f"{(1-df['Outcome'].mean())*100:.1f}% of total", 'green'), unsafe_allow_html=True)
            with c4: st.markdown(mbox("8", "Features", "Clinical variables", 'blue'), unsafe_allow_html=True)

            st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

            t1, t2, t3, t4 = st.tabs(["📋 Statistics", "🥧 Distribution", "📊 Histograms", "🔥 Correlation"])

            with t1:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="sec-title">Descriptive Statistics</div>', unsafe_allow_html=True)
                st.dataframe(df.describe().round(2), use_container_width=True, height=280)
                st.markdown('</div>', unsafe_allow_html=True)

            with t2:
                col_pie, col_bar = st.columns(2, gap="large")
                with col_pie:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    fig_pie = go.Figure(go.Pie(
                        labels=['Non-Diabetic', 'Diabetic'],
                        values=df['Outcome'].value_counts().values,
                        hole=0.5,
                        marker=dict(colors=['#16A34A','#DC2626'],line=dict(color='#FFFFFF',width=2)),
                        textfont=dict(color='#FFFFFF',size=12),
                    ))
                    light_plotly(fig_pie, 320)
                    fig_pie.update_layout(
                        title='Class Distribution',
                        annotations=[dict(text='768',x=0.5,y=0.5,showarrow=False,font=dict(size=18,color='#0F172A',family='JetBrains Mono'))],
                        legend=dict(orientation='h',y=-0.05),
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                with col_bar:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    class_counts = df['Outcome'].value_counts()
                    fig_bar = go.Figure(go.Bar(
                        x=['Non-Diabetic','Diabetic'],
                        y=class_counts.values,
                        marker_color=['#16A34A','#DC2626'],
                        text=class_counts.values,
                        textposition='outside',
                        textfont=dict(color='#64748B',size=11),
                        width=0.5,
                    ))
                    light_plotly(fig_bar, 320)
                    fig_bar.update_layout(title='Patient Count by Class', showlegend=False)
                    st.plotly_chart(fig_bar, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

            with t3:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                feature_cols = [c for c in df.columns if c != 'Outcome']
                sel_feat = st.selectbox("Select feature to visualise", feature_cols)
                fig_hist = go.Figure()
                for outcome, color, name in [(0,'#16A34A','Non-Diabetic'),(1,'#DC2626','Diabetic')]:
                    sub = df[df['Outcome']==outcome][sel_feat]
                    fig_hist.add_trace(go.Histogram(
                        x=sub, name=name, marker_color=color, opacity=0.7,
                        nbinsx=30, marker_line=dict(width=0),
                    ))
                light_plotly(fig_hist, 340)
                fig_hist.update_layout(
                    barmode='overlay', bargap=0.05,
                    title=f'Distribution of {sel_feat} by Outcome',
                    legend=dict(orientation='h', y=-0.1),
                )
                fig_hist.update_xaxes(title_text=sel_feat)
                fig_hist.update_yaxes(title_text='Count')
                st.plotly_chart(fig_hist, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with t4:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                corr = df.corr()
                fig_hm = go.Figure(go.Heatmap(
                    z=corr.values, x=corr.columns, y=corr.columns,
                    colorscale='RdBu_r', zmid=0,
                    text=corr.round(2).values,
                    texttemplate='%{text}',
                    textfont=dict(size=9, color='#0F172A'),
                    colorbar=dict(tickfont=dict(color='#94A3B8',size=9)),
                ))
                light_plotly(fig_hm, 420)
                fig_hm.update_layout(title='Feature Correlation Matrix')
                fig_hm.update_xaxes(tickfont=dict(color='#475569',size=10))
                fig_hm.update_yaxes(tickfont=dict(color='#475569',size=10))
                st.plotly_chart(fig_hm, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="card" style="text-align:center;padding:3rem;color:#94A3B8">Click <strong style="color:#2563EB">Load Dataset</strong> to begin exploration</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# PAGE 6 — PROJECT INFO
# ══════════════════════════════════════════════════════════
elif page == "Project Info":
    banner_html = get_image_base64(r"C:\Users\VICTUS\medical_multiagent\assets\banner.png")
    if banner_html:
        st.markdown(banner_html, unsafe_allow_html=True)
    st.markdown("""
    <div class="page-hdr">
        <h1>ℹ️ Project Description</h1>
        <p>Architecture · Agent pipeline · Dataset · Performance · Future roadmap</p>
    </div>""", unsafe_allow_html=True)

    col_arch, col_tech = st.columns([1.1, 1], gap="large")

    with col_arch:
        st.markdown('<div class="sec-title">System Architecture</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="arch-box">
<span class="b">┌──────────────────────────────────────────────┐</span>
<span class="b">│        MediAI — Medical Multi-Agent System   │</span>
<span class="b">└──────────────────────────────────────────────┘</span>
                          │
               <span class="g">User Query / Patient Data</span>
                          │
                          ▼
<span class="b">┌─────────────────────────────────────────────┐</span>
<span class="b">│     orchestrator.py — LangChain Router      │</span>
<span class="b">│  ┌────────────────┐  ┌────────────────────┐ │</span>
<span class="b">│  │ Mistral Intent │  │ ConversationBuffer │ │</span>
<span class="b">│  │  Classifier    │  │      Memory        │ │</span>
<span class="b">│  └────────────────┘  └────────────────────┘ │</span>
<span class="b">└─────────────────────────────────────────────┘</span>
    │       │       │       │       │       │
    ▼       ▼       ▼       ▼       ▼       ▼
<span class="o">Agent1  Agent2  Agent3  Agent4  Agent5  Agent6</span>
<span class="o"> Data   XGBst   RAG    Expl.  Alert  SHAP+K</span>
    │       │       │       │       │       │
<span class="g">pandas XGBoost FAISS Mistral Rules  SHAP</span>
<span class="g">sklearn        HuggF Pydantic      KMeans</span>
        </div>""", unsafe_allow_html=True)

    with col_tech:
        st.markdown('<div class="sec-title">Dataset & Performance</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card">
            <div style="font-size:0.83rem;color:#475569;line-height:1.9">
                <div><span style="font-weight:700;color:#2563EB">Dataset:</span> Pima Indians Diabetes (UCI)</div>
                <div><span style="font-weight:700;color:#2563EB">Patients:</span> 768 Pima Indian women ≥ 21 years</div>
                <div><span style="font-weight:700;color:#2563EB">Prevalence:</span> 34.9% diabetic (268 / 768)</div>
                <div><span style="font-weight:700;color:#2563EB">Features:</span> 8 clinical variables</div>
                <div><span style="font-weight:700;color:#2563EB">Model:</span> XGBoost — 200 estimators, depth 6</div>
                <div><span style="font-weight:700;color:#2563EB">Accuracy:</span> ~78–82% (stratified 80/20 split)</div>
                <div><span style="font-weight:700;color:#2563EB">AUC-ROC:</span> ~0.85</div>
                <div><span style="font-weight:700;color:#2563EB">Explainability:</span> SHAP TreeExplainer (exact)</div>
                <div><span style="font-weight:700;color:#2563EB">Clustering:</span> K-Means k=3 risk groups</div>
                <div><span style="font-weight:700;color:#2563EB">Top features:</span> Glucose, BMI, Age, DPF</div>
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="sec-title">Technologies</div>', unsafe_allow_html=True)
        techs = ["XGBoost","LangChain","FAISS","Mistral API","SHAP","scikit-learn",
                 "Pydantic v2","sentence-transformers","pandas","Streamlit","Plotly","Docker"]
        st.markdown("".join(f'<span class="tech-tag">{t}</span>' for t in techs), unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # Agent timeline
    st.markdown('<div class="sec-title">Agent Pipeline — Timeline</div>', unsafe_allow_html=True)
    agents = [
        ("🗄️", "Agent 1 — Data Pipeline", "agent1_data.py",
         "Downloads Pima Diabetes CSV, replaces impossible zeros in Glucose/BMI/BP/Insulin/SkinThickness with median values, applies StandardScaler normalization.",
         ["pandas","scikit-learn","requests"]),
        ("🤖", "Agent 2 — XGBoost Predictor", "agent2_predict.py",
         "Trains XGBoost classifier (200 trees, depth 6, lr=0.1). Model cached as JSON. Returns probability score, class label, and full classification report.",
         ["XGBoost","train_test_split","joblib"]),
        ("📚", "Agent 3 — RAG Engine", "agent3_rag.py",
         "Embeds built-in diabetes knowledge + PDFs from knowledge_base/ using sentence-transformers. FAISS index with Mistral RetrievalQA for grounded clinical answers.",
         ["FAISS","LangChain","HuggingFace","Mistral"]),
        ("🧾", "Agent 4 — Structured Explainer", "agent4_explain.py",
         "Calls Mistral with Pydantic v2 structured output to generate a typed DiabetesExplanation — risk level, key factors, medical summary, lifestyle recommendations.",
         ["Mistral API","Pydantic v2","structured output"]),
        ("🚨", "Agent 5 — Clinical Alert Engine", "agent5_alert.py",
         "Threshold-based rules on all 8 vitals produce prioritised MedicalAlert dataclasses with risk level, alert list, recommended tests, and immediate-action flag.",
         ["dataclasses","clinical thresholds","risk scoring"]),
        ("📊", "Agent 6 — SHAP + Clustering", "agent6_shap.py",
         "K-Means (k=3) assigns patients to risk clusters. SHAP TreeExplainer ranks feature contributions. Provides waterfall data and dependency scatter for visualisation.",
         ["SHAP","K-Means","TreeExplainer"]),
    ]
    cols_ag = st.columns(2)
    for i, (icon, title, file, desc, tags) in enumerate(agents):
        with cols_ag[i % 2]:
            tags_html = "".join(f'<span class="tech-tag">{t}</span>' for t in tags)
            st.markdown(f"""
            <div class="agent-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:0.3rem">
                    <h4>{icon} {title}</h4>
                    <code style="font-size:0.64rem;color:#94A3B8;background:#F8FAFC;padding:0.1rem 0.4rem;border-radius:4px;white-space:nowrap">{file}</code>
                </div>
                <p>{desc}</p>
                <div style="margin-top:0.55rem">{tags_html}</div>
            </div>""", unsafe_allow_html=True)

    # Architecture Diagram
    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-title">System Architecture Diagram</div>', unsafe_allow_html=True)
    arch_html = get_image_base64(r"C:\Users\VICTUS\medical_multiagent\assets\architecture.png")
    if arch_html:
        st.markdown(arch_html, unsafe_allow_html=True)

    # UML Diagram
    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-title">UML Class Diagram</div>', unsafe_allow_html=True)
    uml_html = get_image_base64(r"C:\Users\VICTUS\medical_multiagent\assets\uml_diagram.png")
    if uml_html:
        st.markdown(uml_html, unsafe_allow_html=True)

    # Roadmap
    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-title">Future Improvements</div>', unsafe_allow_html=True)
    roadmap = [
        ("🔐","Authentication & RBAC","Patient vs physician role-based views with secure login"),
        ("🏥","EHR Integration","HL7 FHIR API connection to hospital systems"),
        ("📈","Longitudinal Tracking","Monitor patient risk trajectory over time"),
        ("🤖","LLM Fine-tuning","Fine-tune Mistral on PubMed and clinical notes"),
        ("🌐","Multi-Disease","Extend to hypertension, CKD, cardiovascular disease"),
        ("☁️","Cloud Deployment","Azure Medical AI / AWS HealthLake production deploy"),
    ]
    rc = st.columns(3)
    for i, (icon, title, desc) in enumerate(roadmap):
        with rc[i % 3]:
            st.markdown(f"""
            <div class="card" style="padding:1rem">
                <div style="font-size:1.3rem;margin-bottom:0.4rem">{icon}</div>
                <div style="font-size:0.83rem;font-weight:700;color:#0F172A;margin-bottom:0.2rem">{title}</div>
                <div style="font-size:0.75rem;color:#64748B">{desc}</div>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# PAGE 7 — ABOUT
# ══════════════════════════════════════════════════════════
elif page == "About":
    banner_html = get_image_base64(r"C:\Users\VICTUS\medical_multiagent\assets\banner.png")
    if banner_html:
        st.markdown(banner_html, unsafe_allow_html=True)
    st.markdown("""
    <div class="page-hdr">
        <h1>👤 About</h1>
        <p>Project author · Academic context · Technologies</p>
    </div>""", unsafe_allow_html=True)

    # ── Author cards (two columns) ──
    col_a1, col_a2 = st.columns(2, gap="large")

    with col_a1:
        st.markdown("""
        <div style="background:#FFFFFF;border-radius:20px;border:1px solid #E2E8F0;
                    box-shadow:0 4px 24px rgba(0,0,0,0.08);padding:2.5rem 2rem 2rem;
                    text-align:center;border-top:4px solid #2563EB">
            <div style="width:80px;height:80px;background:linear-gradient(135deg,#2563EB,#1D4ED8);
                        border-radius:50%;display:flex;align-items:center;justify-content:center;
                        margin:0 auto 1.1rem;box-shadow:0 6px 18px rgba(37,99,235,0.28)">
                <span style="font-size:1.7rem;font-weight:800;color:#FFFFFF;font-family:Inter,sans-serif">AA</span>
            </div>
            <div style="font-size:1.35rem;font-weight:800;color:#0F172A;margin-bottom:0.2rem">Ahmed Almuharaq</div>
            <div style="font-size:0.82rem;font-weight:700;color:#2563EB;text-transform:uppercase;
                        letter-spacing:0.08em;margin-bottom:0.2rem">M1 IoT Student</div>
            <div style="font-size:0.78rem;color:#64748B;margin-bottom:1.4rem">
                Universit&#233; Marie et Louis Pasteur &#183; Montb&#233;liard
            </div>
            <div style="display:flex;gap:0.65rem;justify-content:center;margin-bottom:1.4rem">
                <a href="https://github.com/AhmedAlmuharaq" target="_blank"
                   style="display:inline-flex;align-items:center;gap:0.4rem;background:#1E293B;color:#FFFFFF;
                          text-decoration:none;padding:0.45rem 1rem;border-radius:8px;font-size:0.78rem;font-weight:700">
                    GitHub
                </a>
                <a href="https://www.linkedin.com/in/almuharaqa/" target="_blank"
                   style="display:inline-flex;align-items:center;gap:0.4rem;background:#0A66C2;color:#FFFFFF;
                          text-decoration:none;padding:0.45rem 1rem;border-radius:8px;font-size:0.78rem;font-weight:700">
                    LinkedIn
                </a>
            </div>
            <div style="font-size:0.65rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.08em;
                        font-weight:700;margin-bottom:0.55rem">Skills</div>
            <div>
                <span style="background:#DBEAFE;color:#1D4ED8;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">Python</span>
                <span style="background:#D1FAE5;color:#065F46;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">ML/AI</span>
                <span style="background:#FEF3C7;color:#92400E;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">IoT</span>
                <span style="background:#EDE9FE;color:#5B21B6;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">LangChain</span>
                <span style="background:#FCE7F3;color:#9D174D;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">XGBoost</span>
                <span style="background:#FEE2E2;color:#991B1B;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">SHAP</span>
                <span style="background:#E0F2FE;color:#0369A1;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">Docker</span>
                <span style="background:#F0FDF4;color:#166534;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">Streamlit</span>
            </div>
        </div>""", unsafe_allow_html=True)

    with col_a2:
        st.markdown("""
        <div style="background:#FFFFFF;border-radius:20px;border:1px solid #E2E8F0;
                    box-shadow:0 4px 24px rgba(0,0,0,0.08);padding:2.5rem 2rem 2rem;
                    text-align:center;border-top:4px solid #7C3AED">
            <div style="width:80px;height:80px;background:linear-gradient(135deg,#7C3AED,#6D28D9);
                        border-radius:50%;display:flex;align-items:center;justify-content:center;
                        margin:0 auto 1.1rem;box-shadow:0 6px 18px rgba(124,58,237,0.28)">
                <span style="font-size:1.7rem;font-weight:800;color:#FFFFFF;font-family:Inter,sans-serif">MD</span>
            </div>
            <div style="font-size:1.35rem;font-weight:800;color:#0F172A;margin-bottom:0.2rem">Malick Diop</div>
            <div style="font-size:0.82rem;font-weight:700;color:#7C3AED;text-transform:uppercase;
                        letter-spacing:0.08em;margin-bottom:0.2rem">M1 IoT Student</div>
            <div style="font-size:0.78rem;color:#64748B;margin-bottom:1.4rem">
                Universit&#233; Marie et Louis Pasteur &#183; Montb&#233;liard
            </div>
            <div style="display:flex;gap:0.65rem;justify-content:center;margin-bottom:1.4rem">
                <div style="display:inline-flex;align-items:center;background:#F1F5F9;color:#64748B;
                            padding:0.45rem 1rem;border-radius:8px;font-size:0.78rem;font-weight:700">
                    M1 IoT Partner
                </div>
            </div>
            <div style="font-size:0.65rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.08em;
                        font-weight:700;margin-bottom:0.55rem">Program</div>
            <div>
                <span style="background:#EDE9FE;color:#5B21B6;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">M1 Internet of Things</span>
                <span style="background:#DBEAFE;color:#1D4ED8;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">AI Course</span>
                <span style="background:#D1FAE5;color:#065F46;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">2025&#8211;2026</span>
                <span style="background:#FEF3C7;color:#92400E;border-radius:999px;padding:0.18rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.12rem;display:inline-block">Supervisor: Prof. cguyeux</span>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="hr" style="margin-top:2rem"></div>', unsafe_allow_html=True)

    # ── Project section ──
    st.markdown("""
    <div style="background:#FFFFFF;border-radius:16px;border:1px solid #E2E8F0;
                box-shadow:0 2px 12px rgba(0,0,0,0.06);padding:2rem;margin-bottom:1.5rem">
        <div style="font-size:1.35rem;font-weight:800;color:#0F172A;margin-bottom:0.3rem">
            Medical AI Multi-Agent System for Diabetes Risk Assessment
        </div>
        <div style="font-size:0.8rem;color:#94A3B8;margin-bottom:1.2rem;font-weight:500">
            Academic project · M1 IoT · 2025–2026
        </div>
        <div style="font-size:0.87rem;color:#475569;line-height:1.8">
            A production-grade AI platform that combines <strong style="color:#2563EB">6 specialised agents</strong>
            to deliver end-to-end diabetes risk analysis. The system integrates classical machine learning
            (XGBoost), explainable AI (SHAP), retrieval-augmented generation (FAISS + Mistral LLM),
            and unsupervised clustering (K-Means) into a unified pipeline orchestrated by a
            <strong style="color:#2563EB">LangChain Router</strong> with persistent conversation memory.
            All agents cooperate seamlessly — from raw data ingestion through prediction, explanation,
            alert generation, and interactive clinical Q&A.
        </div>
    </div>""", unsafe_allow_html=True)

    # ── 6 Agents grid (3×2) ──
    st.markdown('<div class="sec-title">The 6 Agents</div>', unsafe_allow_html=True)
    agents_grid = [
        ("⚙️", "Agent 1 — Data Preprocessing",     "pandas · scikit-learn",
         "Downloads Pima dataset, replaces invalid zeros with median imputation, applies StandardScaler normalization."),
        ("🎯", "Agent 2 — XGBoost Prediction",      "~76–82% accuracy",
         "Gradient boosted classifier with 200 trees. Cached model JSON. Returns probability + classification report."),
        ("📚", "Agent 3 — Medical RAG",             "FAISS · LangChain",
         "Embeds medical corpus + PDFs into FAISS. Mistral RetrievalQA answers clinical questions with source attribution."),
        ("🤖", "Agent 4 — Mistral LLM Explainer",  "Pydantic v2 · Structured Output",
         "Calls Mistral with structured output to generate typed DiabetesExplanation: risk level, factors, recommendations."),
        ("⚠️", "Agent 5 — Risk Alert Engine",       "Clinical monitoring",
         "Threshold rules on 8 vitals produce prioritised MedicalAlert with risk level, recommended tests, and urgency flag."),
        ("📊", "Agent 6 — SHAP + Clustering",       "Explainability · K-Means k=3",
         "SHAP TreeExplainer ranks feature contributions. K-Means assigns patients to risk clusters for stratification."),
    ]
    ag_cols = st.columns(3)
    for i, (icon, title, subtitle, desc) in enumerate(agents_grid):
        with ag_cols[i % 3]:
            st.markdown(f"""
            <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:14px;
                        padding:1.2rem;margin-bottom:0.8rem;border-top:3px solid #2563EB;
                        box-shadow:0 2px 8px rgba(0,0,0,0.05)">
                <div style="font-size:1.6rem;margin-bottom:0.5rem">{icon}</div>
                <div style="font-size:0.87rem;font-weight:700;color:#0F172A;margin-bottom:0.2rem">{title}</div>
                <div style="font-size:0.7rem;font-weight:700;color:#2563EB;text-transform:uppercase;
                            letter-spacing:0.05em;margin-bottom:0.5rem">{subtitle}</div>
                <div style="font-size:0.77rem;color:#64748B;line-height:1.55">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # ── Tech stack (4 columns) ──
    st.markdown('<div class="sec-title">Technology Stack</div>', unsafe_allow_html=True)
    tech_cols_data = [
        ("ML / AI",   "#DBEAFE", "#1D4ED8", ["XGBoost","scikit-learn","SHAP","K-Means"]),
        ("LLM / RAG", "#EDE9FE", "#5B21B6", ["Mistral API","LangChain","FAISS","HuggingFace"]),
        ("Data",      "#D1FAE5", "#065F46", ["pandas","NumPy","Pima Dataset"]),
        ("Interface", "#FEF3C7", "#92400E", ["Streamlit","Plotly","Docker"]),
    ]
    tc = st.columns(4)
    for i, (group, bg, fg, tags) in enumerate(tech_cols_data):
        with tc[i]:
            badges = "".join(f'<span style="display:inline-block;background:{bg};color:{fg};border-radius:999px;padding:0.22rem 0.7rem;font-size:0.7rem;font-weight:700;margin:0.2rem 0.1rem">{t}</span>' for t in tags)
            st.markdown(f"""
            <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;
                        padding:1rem;box-shadow:0 1px 4px rgba(0,0,0,0.04)">
                <div style="font-size:0.7rem;font-weight:800;color:{fg};text-transform:uppercase;
                            letter-spacing:0.08em;margin-bottom:0.6rem">{group}</div>
                <div>{badges}</div>
            </div>""", unsafe_allow_html=True)

    # Footer
    st.markdown('<div class="hr" style="margin-top:1.5rem"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center;padding:1rem;font-size:0.76rem;color:#94A3B8">
        Built by <strong style="color:#2563EB">Ahmed Almuharaq</strong> &amp;
        <strong style="color:#7C3AED">Malick Diop</strong> &#183;
        M1 IoT &#183; Universit&#233; Marie et Louis Pasteur &#183; 2025&#8211;2026 &#183;
        Pima Indians Diabetes dataset (Smith et al., 1988) &#183;
        Powered by Mistral AI &#183; LangChain &#183; Streamlit
    </div>""", unsafe_allow_html=True)
