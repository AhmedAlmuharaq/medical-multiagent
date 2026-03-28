import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

fig, ax = plt.subplots(figsize=(22, 16))
ax.set_xlim(0, 22)
ax.set_ylim(0, 16)
ax.axis('off')
fig.patch.set_facecolor('#F8FAFC')

C_HEADER  = '#2563EB'
C_HDR_TXT = '#FFFFFF'
C_BODY    = '#FFFFFF'
C_BORDER  = '#CBD5E1'
C_ATTR    = '#1E293B'
C_METHOD  = '#1D4ED8'
C_DIV     = '#E2E8F0'
C_ARROW_C = '#2563EB'
C_ARROW_D = '#64748B'

HDR_H = 0.52
ROW_H = 0.30
PAD   = 0.18

def draw_class(ax, x, y, width, name, attributes, methods):
    n_attr  = len(attributes)
    n_meth  = len(methods)
    h_attr  = n_attr * ROW_H + PAD * 2
    h_meth  = n_meth * ROW_H + PAD * 2
    total_h = HDR_H + h_attr + h_meth

    # shadow
    shadow = mpatches.FancyBboxPatch(
        (x + 0.06, y - 0.06), width, total_h,
        boxstyle="round,pad=0.04", linewidth=0,
        facecolor='#CBD5E1', zorder=1)
    ax.add_patch(shadow)

    # body
    body = mpatches.FancyBboxPatch(
        (x, y), width, total_h,
        boxstyle="round,pad=0.04", linewidth=1.5,
        edgecolor=C_BORDER, facecolor=C_BODY, zorder=2)
    ax.add_patch(body)

    # header bg
    hdr = mpatches.FancyBboxPatch(
        (x, y + total_h - HDR_H), width, HDR_H,
        boxstyle="round,pad=0.04", linewidth=0,
        facecolor=C_HEADER, zorder=3)
    ax.add_patch(hdr)

    # class name
    ax.text(x + width / 2, y + total_h - HDR_H / 2, name,
            ha='center', va='center', fontsize=9.0, fontweight='bold',
            color=C_HDR_TXT, zorder=4, fontfamily='monospace')

    # attributes
    attr_top = y + total_h - HDR_H
    ax.plot([x, x + width], [attr_top, attr_top], color=C_DIV, lw=1.2, zorder=4)
    for i, attr in enumerate(attributes):
        ty = attr_top - PAD - (i + 0.5) * ROW_H
        ax.text(x + PAD * 1.5, ty, '  ' + attr,
                ha='left', va='center', fontsize=7.3, color=C_ATTR,
                zorder=4, fontfamily='monospace')

    # divider
    div_y = attr_top - h_attr
    ax.plot([x, x + width], [div_y, div_y], color=C_DIV, lw=1.2, zorder=4)

    # methods
    for i, meth in enumerate(methods):
        ty = div_y - PAD - (i + 0.5) * ROW_H
        ax.text(x + PAD * 1.5, ty, '  ' + meth,
                ha='left', va='center', fontsize=7.3, color=C_METHOD,
                zorder=4, fontfamily='monospace')

    return dict(
        cx=x + width / 2,
        cy_top=y + total_h,
        cy_bot=y,
        cy_mid=y + total_h / 2,
        cx_l=x,
        cx_r=x + width,
        x=x, y=y, w=width, h=total_h
    )

def composition_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle='-|>',
                    color=C_ARROW_C,
                    lw=1.6,
                    mutation_scale=14,
                    connectionstyle='arc3,rad=0.0'))
    dx, dy = x2 - x1, y2 - y1
    length = np.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    px, py = -uy * 0.12, ux * 0.12
    dm = 0.22
    pts = [
        (x1, y1),
        (x1 + ux * dm / 2 + px, y1 + uy * dm / 2 + py),
        (x1 + ux * dm,          y1 + uy * dm),
        (x1 + ux * dm / 2 - px, y1 + uy * dm / 2 - py),
    ]
    diamond = plt.Polygon(pts, closed=True, facecolor=C_ARROW_C,
                          edgecolor=C_ARROW_C, lw=1, zorder=5)
    ax.add_patch(diamond)

def dependency_arrow(ax, x1, y1, x2, y2, label=''):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle='-|>',
                    color=C_ARROW_D,
                    lw=1.4,
                    linestyle='dashed',
                    mutation_scale=12,
                    connectionstyle='arc3,rad=0.12'))
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.14, label, ha='center', va='bottom',
                fontsize=6.5, color=C_ARROW_D, style='italic')

# ── Positions ──────────────────────────────────────────────────────────────
W_ORCH = 5.0
W_AGT  = 3.1
GAP    = 0.28

orch_x = (22 - W_ORCH) / 2
orch_y = 10.0

total_w = 6 * W_AGT + 5 * GAP
start_x = (22 - total_w) / 2
agent_y = 1.2

boxes = {}

boxes['orch'] = draw_class(ax, orch_x, orch_y, W_ORCH,
    'MedicalOrchestrator',
    ['agents : dict',
     'memory : ConversationBufferMemory',
     'llm : ChatMistralAI'],
    ['route_query(query: str) : str',
     'run(query, patient) : dict',
     'get_agent(name: str) : Agent'])

ax1 = start_x + 0 * (W_AGT + GAP)
boxes['data'] = draw_class(ax, ax1, agent_y, W_AGT,
    'DataAgent  [Agent 1]',
    ['scaler : StandardScaler',
     'df : DataFrame'],
    ['preprocess() : ndarray',
     'download_data() : None',
     'clean_zeros() : DataFrame'])

ax2 = start_x + 1 * (W_AGT + GAP)
boxes['pred'] = draw_class(ax, ax2, agent_y, W_AGT,
    'PredictAgent  [Agent 2]',
    ['model : XGBClassifier',
     'accuracy : float'],
    ['train(X, y) : None',
     'predict(x) : dict',
     'get_report() : str'])

ax3 = start_x + 2 * (W_AGT + GAP)
boxes['rag'] = draw_class(ax, ax3, agent_y, W_AGT,
    'RAGAgent  [Agent 3]',
    ['db : FAISS',
     'embeddings : HuggingFaceEmbeddings'],
    ['build_index(docs) : None',
     'search(query) : list',
     'load_index() : FAISS'])

ax4 = start_x + 3 * (W_AGT + GAP)
boxes['expl'] = draw_class(ax, ax4, agent_y, W_AGT,
    'ExplainAgent  [Agent 4]',
    ['llm : ChatMistralAI',
     'output_parser : PydanticParser'],
    ['explain(pred) : Explanation',
     'generate_report() : dict'])

ax5 = start_x + 4 * (W_AGT + GAP)
boxes['alert'] = draw_class(ax, ax5, agent_y, W_AGT,
    'AlertAgent  [Agent 5]',
    ['thresholds : dict',
     'risk_level : str'],
    ['check_vitals(data) : list',
     'generate_alerts() : dict',
     'get_risk_score() : float'])

ax6 = start_x + 5 * (W_AGT + GAP)
boxes['shap'] = draw_class(ax, ax6, agent_y, W_AGT,
    'SHAPAgent  [Agent 6]',
    ['explainer : TreeExplainer',
     'kmeans : KMeans'],
    ['compute_shap(x) : ndarray',
     'cluster_patient(x) : int',
     'get_feature_importance() : dict'])

# ── Composition: Orchestrator -> each agent ───────────────────────────────
orch = boxes['orch']
for key in ['data', 'pred', 'rag', 'expl', 'alert', 'shap']:
    b = boxes[key]
    composition_arrow(ax, orch['cx'], orch['cy_bot'], b['cx'], b['cy_top'])

# ── Dependencies ──────────────────────────────────────────────────────────
# PredictAgent <- DataAgent
d  = boxes['data']
p  = boxes['pred']
dependency_arrow(ax, d['cx_r'], d['cy_mid'], p['cx_l'], p['cy_mid'], 'uses')

# SHAPAgent <- PredictAgent
pr = boxes['pred']
s  = boxes['shap']
dependency_arrow(ax, pr['cx'], pr['cy_top'] + 0.1, s['cx'], s['cy_top'] + 0.1, 'uses')

# ExplainAgent <- AlertAgent
al = boxes['alert']
e  = boxes['expl']
dependency_arrow(ax, al['cx_l'], al['cy_mid'], e['cx_r'], e['cy_mid'], 'uses')

# ── Legend ────────────────────────────────────────────────────────────────
lx, ly = 0.3, 0.5
ax.plot([lx, lx + 0.55], [ly + 0.25, ly + 0.25], color=C_ARROW_C, lw=2)
ax.scatter([lx], [ly + 0.25], marker='D', s=50, color=C_ARROW_C, zorder=6)
ax.annotate('', xy=(lx + 0.55, ly + 0.25), xytext=(lx + 0.45, ly + 0.25),
            arrowprops=dict(arrowstyle='-|>', color=C_ARROW_C,
                            lw=1.5, mutation_scale=11))
ax.text(lx + 0.7, ly + 0.25, 'Composition (Orchestrator owns agent)',
        va='center', fontsize=7.5, color=C_ATTR)

ax.annotate('', xy=(lx + 0.55, ly), xytext=(lx, ly),
            arrowprops=dict(arrowstyle='-|>', color=C_ARROW_D,
                            lw=1.4, linestyle='dashed', mutation_scale=11))
ax.text(lx + 0.7, ly, 'Dependency (agent uses another agent)',
        va='center', fontsize=7.5, color=C_ATTR)

# ── Title ─────────────────────────────────────────────────────────────────
ax.text(11, 15.5,
        'UML Class Diagram  -  Medical AI Multi-Agent System',
        ha='center', va='center', fontsize=13.5, fontweight='bold',
        color='#0F172A')
ax.text(11, 15.05,
        'MedicalOrchestrator coordinates 6 specialised agents via LangChain Router',
        ha='center', va='center', fontsize=8.8, color='#64748B')

# ── Save ──────────────────────────────────────────────────────────────────
out = Path('C:/Users/VICTUS/medical_multiagent/assets/uml_diagram.png')
out.parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout(pad=0.3)
plt.savefig(str(out), dpi=300, bbox_inches='tight',
            facecolor='#F8FAFC', edgecolor='none')
plt.close()
print('Saved:', out, ' -', out.stat().st_size // 1024, 'KB')
