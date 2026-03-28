import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

fig, ax = plt.subplots(figsize=(16, 10))
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis('off')
fig.patch.set_facecolor('#F8FAFC')

# ── Colours ──────────────────────────────────────────────────────────────────
C_BG        = '#F8FAFC'
C_BLUE      = '#2563EB'
C_BLUE_L    = '#DBEAFE'
C_PURPLE    = '#7C3AED'
C_PURPLE_L  = '#EDE9FE'
C_GREEN     = '#16A34A'
C_GREEN_L   = '#DCFCE7'
C_ORANGE    = '#EA580C'
C_ORANGE_L  = '#FFEDD5'
C_RAG       = '#0284C7'
C_RAG_L     = '#E0F2FE'
C_EXPL      = '#9333EA'
C_EXPL_L    = '#F3E8FF'
C_RED       = '#DC2626'
C_RED_L     = '#FEE2E2'
C_TEAL      = '#0D9488'
C_TEAL_L    = '#CCFBF1'
C_DATA      = '#475569'
C_DATA_L    = '#F1F5F9'
C_BORDER    = '#CBD5E1'
C_TEXT_D    = '#0F172A'
C_TEXT_M    = '#1E293B'
C_TEXT_S    = '#64748B'
C_ARROW     = '#94A3B8'

# ── Helper: rounded box ───────────────────────────────────────────────────────
def rbox(ax, x, y, w, h, fc, ec, lw=1.5, radius=0.18, zorder=3, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad={radius}",
                       linewidth=lw, edgecolor=ec, facecolor=fc,
                       zorder=zorder, alpha=alpha)
    ax.add_patch(p)
    return dict(cx=x+w/2, cy=y+h/2, top=y+h, bot=y, left=x, right=x+w,
                x=x, y=y, w=w, h=h)

def label(ax, x, y, text, size=9, weight='normal', color='#0F172A',
          ha='center', va='center', zorder=6, family='sans-serif'):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, fontweight=weight,
            color=color, zorder=zorder, fontfamily=family,
            multialignment='center')

def sublabel(ax, x, y, text, size=7.2, color='#475569'):
    ax.text(x, y, text, ha='center', va='center', fontsize=size,
            color=color, zorder=6, style='italic')

def layer_band(ax, y, h, color, alpha=0.06, label_text='', lx=0.18):
    band = FancyBboxPatch((0.18, y), 15.64, h,
                          boxstyle="round,pad=0.12", linewidth=0,
                          facecolor=color, alpha=alpha, zorder=1)
    ax.add_patch(band)
    if label_text:
        ax.text(lx + 0.05, y + h/2, label_text,
                ha='left', va='center', fontsize=7.0,
                color=color, fontweight='bold', rotation=0,
                alpha=0.55, zorder=2)

def arrow_down(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.6):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle='-|>', color=color, lw=lw,
                    mutation_scale=13,
                    connectionstyle='arc3,rad=0.0'),
                zorder=4)

# ── Background layer bands ────────────────────────────────────────────────────
layer_band(ax, 8.30, 1.30, C_BLUE,   alpha=0.07)
layer_band(ax, 6.40, 1.55, C_PURPLE, alpha=0.07)
layer_band(ax, 3.50, 2.60, C_GREEN,  alpha=0.05)
layer_band(ax, 0.60, 2.65, C_DATA,   alpha=0.06)

# ── Layer labels (right side) ─────────────────────────────────────────────────
for ly, lh, txt, col in [
    (8.30, 1.30, 'UI Layer',         C_BLUE),
    (6.40, 1.55, 'Orchestration',    C_PURPLE),
    (3.50, 2.60, 'Agent Layer',      C_GREEN),
    (0.60, 2.65, 'Data Layer',       C_DATA),
]:
    ax.text(15.55, ly + lh/2, txt,
            ha='right', va='center', fontsize=6.8,
            color=col, fontweight='bold', alpha=0.55, zorder=2)

# ══════════════════════════════════════════════════════════════════════════════
# TOP LAYER — UI
# ══════════════════════════════════════════════════════════════════════════════
ui = rbox(ax, 5.5, 8.50, 5.0, 0.85, C_BLUE_L, C_BLUE, lw=2.2, zorder=4)
label(ax, ui['cx'], ui['cy']+0.12, 'Streamlit Dashboard',
      size=10.5, weight='bold', color=C_BLUE)
sublabel(ax, ui['cx'], ui['cy']-0.18, 'app.py  ·  7 pages  ·  Plotly charts  ·  Patient input form')

# ══════════════════════════════════════════════════════════════════════════════
# MIDDLE LAYER — Orchestrator
# ══════════════════════════════════════════════════════════════════════════════
orch = rbox(ax, 4.5, 6.60, 7.0, 1.10, C_PURPLE_L, C_PURPLE, lw=2.2, zorder=4)
label(ax, orch['cx'], orch['cy']+0.24,
      'MedicalOrchestrator  —  LangChain Router',
      size=10.5, weight='bold', color=C_PURPLE)
sublabel(ax, orch['cx'], orch['cy']-0.04,
         'orchestrator.py  ·  Mistral Intent Classifier  ·  ConversationBufferMemory')
sublabel(ax, orch['cx'], orch['cy']-0.28,
         'Keyword fallback routing  ·  6 specialised agents')

# ══════════════════════════════════════════════════════════════════════════════
# AGENT LAYER — 6 boxes
# ══════════════════════════════════════════════════════════════════════════════
W_A = 2.28
GAP = 0.145
total_w = 6*W_A + 5*GAP
sx = (16 - total_w) / 2

agent_defs = [
    (C_GREEN_L,  C_GREEN,  'Agent 1',  'Data Pipeline',   'pandas · scikit-learn\nStandardScaler · CSV'),
    (C_ORANGE_L, C_ORANGE, 'Agent 2',  'XGBoost Predict', 'XGBoost · 200 trees\naccuracy ~80%'),
    (C_RAG_L,    C_RAG,    'Agent 3',  'RAG Engine',      'FAISS · LangChain\nMistral · HuggingFace'),
    (C_EXPL_L,   C_EXPL,   'Agent 4',  'Explainer',       'Mistral API\nPydantic v2 output'),
    (C_RED_L,    C_RED,    'Agent 5',  'Alert Engine',    'Clinical rules\nrisk thresholds'),
    (C_TEAL_L,   C_TEAL,   'Agent 6',  'SHAP + Cluster',  'SHAP TreeExplainer\nK-Means k=3'),
]

agent_boxes = []
for i, (fc, ec, ag, title, sub) in enumerate(agent_defs):
    ax_i = sx + i * (W_A + GAP)
    b = rbox(ax, ax_i, 3.65, W_A, 2.15, fc, ec, lw=1.8, zorder=4)
    # Agent badge
    badge = FancyBboxPatch((ax_i + 0.10, 3.65 + 1.62), W_A - 0.20, 0.38,
                           boxstyle="round,pad=0.06", linewidth=0,
                           facecolor=ec, zorder=5)
    ax.add_patch(badge)
    label(ax, b['cx'], 3.65+1.81, ag, size=7.5, weight='bold', color='white')
    label(ax, b['cx'], 3.65+1.27, title, size=8.2, weight='bold', color=ec)
    # sub lines
    lines = sub.split('\n')
    for j, ln in enumerate(lines):
        ax.text(b['cx'], 3.65+0.88 - j*0.38, ln,
                ha='center', va='center', fontsize=6.5,
                color='#374151', zorder=6)
    agent_boxes.append(b)

# ══════════════════════════════════════════════════════════════════════════════
# DATA LAYER
# ══════════════════════════════════════════════════════════════════════════════
data_items = [
    ('Pima Diabetes Dataset',    '768 patients · 8 features · UCI',  '#1D4ED8'),
    ('FAISS Vector Index',       'sentence-transformers embeddings',  '#6D28D9'),
    ('Medical Knowledge Base',   'Built-in text + knowledge_base/ PDFs', '#0E7490'),
]
dw = 4.40
dgap = 0.28
dtotal = 3*dw + 2*dgap
dsx = (16 - dtotal) / 2
for i, (title, sub, col) in enumerate(data_items):
    dx = dsx + i*(dw+dgap)
    b = rbox(ax, dx, 0.80, dw, 1.05, C_DATA_L, col, lw=1.6, zorder=4, radius=0.12)
    label(ax, b['cx'], b['cy']+0.20, title, size=8.0, weight='bold', color=col)
    sublabel(ax, b['cx'], b['cy']-0.16, sub, size=6.8, color='#475569')

# ══════════════════════════════════════════════════════════════════════════════
# ARROWS
# ══════════════════════════════════════════════════════════════════════════════
# UI -> Orchestrator
arrow_down(ax, ui['cx'], ui['bot'], orch['cx'], orch['top'],
           color=C_BLUE, lw=2.0)

# Orchestrator -> each agent (fan out)
for b in agent_boxes:
    arrow_down(ax, orch['cx'], orch['bot'], b['cx'], b['top'],
               color=C_PURPLE, lw=1.5)

# Agent 1 -> Data layer (left data box)
d_cx = dsx + 0*(dw+dgap) + dw/2
arrow_down(ax, agent_boxes[0]['cx'], agent_boxes[0]['bot'],
           d_cx, 0.80+1.05, color=C_GREEN, lw=1.4)

# Agent 2 -> Data layer (left data box)
arrow_down(ax, agent_boxes[1]['cx'], agent_boxes[1]['bot'],
           d_cx + 0.15, 0.80+1.05, color=C_ORANGE, lw=1.4)

# Agent 3 -> FAISS box
d_cx2 = dsx + 1*(dw+dgap) + dw/2
arrow_down(ax, agent_boxes[2]['cx'], agent_boxes[2]['bot'],
           d_cx2, 0.80+1.05, color=C_RAG, lw=1.4)

# Agent 4 -> Knowledge base box
d_cx3 = dsx + 2*(dw+dgap) + dw/2
arrow_down(ax, agent_boxes[3]['cx'], agent_boxes[3]['bot'],
           d_cx3 - 0.15, 0.80+1.05, color=C_EXPL, lw=1.4)

# Agent 5 -> Data box
arrow_down(ax, agent_boxes[4]['cx'], agent_boxes[4]['bot'],
           d_cx + 0.32, 0.80+1.05, color=C_RED, lw=1.4)

# Agent 6 -> Data box
arrow_down(ax, agent_boxes[5]['cx'], agent_boxes[5]['bot'],
           d_cx + 0.48, 0.80+1.05, color=C_TEAL, lw=1.4)

# ══════════════════════════════════════════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════════════════════════════════════════
ax.text(8, 9.72,
        'Medical AI Multi-Agent System — Architecture',
        ha='center', va='center', fontsize=14.5, fontweight='bold',
        color=C_TEXT_D, zorder=7)
ax.text(8, 9.42,
        'LangChain · XGBoost · SHAP · FAISS · Mistral API · Streamlit',
        ha='center', va='center', fontsize=8.5,
        color=C_TEXT_S, zorder=7)

# ── Thin top rule ──
ax.plot([0.28, 15.72], [9.30, 9.30], color=C_BORDER, lw=1.0, zorder=3)

# ── Bottom rule + footer ──
ax.plot([0.28, 15.72], [0.42, 0.42], color=C_BORDER, lw=1.0, zorder=3)
ax.text(8, 0.20,
        'Ahmed Almuharaq & Malick Diop  \u2014  M1 IoT  \u2014  '
        'Universit\u00e9 Marie et Louis Pasteur  \u2014  2025\u20132026',
        ha='center', va='center', fontsize=7.8,
        color=C_TEXT_S, zorder=7)

# ── Save ──────────────────────────────────────────────────────────────────────
out = Path('C:/Users/VICTUS/medical_multiagent/assets/architecture.png')
out.parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout(pad=0.2)
plt.savefig(str(out), dpi=300, bbox_inches='tight',
            facecolor=C_BG, edgecolor='none')
plt.close()
print('Saved:', out, ' -', out.stat().st_size // 1024, 'KB')
