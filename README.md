# 🏥 Medical AI Multi-Agent System

![banner](assets/banner.png)

## 🎯 Overview

A production-grade medical AI platform combining **6 specialized agents** for end-to-end diabetes risk assessment. The system integrates classical machine learning (XGBoost), explainable AI (SHAP), retrieval-augmented generation (FAISS + Mistral LLM), and unsupervised clustering (K-Means) into a unified pipeline orchestrated by a **LangChain Router** with persistent conversation memory.

---

## 🤖 The 6 Agents

| Agent | Role | Technology |
|-------|------|------------|
| Agent 1 | Data Preprocessing | pandas, scikit-learn |
| Agent 2 | Diabetes Prediction | XGBoost (~76–82% accuracy) |
| Agent 3 | Medical RAG | FAISS + LangChain |
| Agent 4 | LLM Explanation | Mistral API + Pydantic v2 |
| Agent 5 | Risk Alerts | Clinical rules engine |
| Agent 6 | SHAP + Clustering | K-Means + SHAP values |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Mistral API key (free at [console.mistral.ai](https://console.mistral.ai))

### Installation

```bash
git clone https://github.com/AhmedAlmuharaq/medical-multiagent.git
cd medical-multiagent
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_api_key_here
```

> The app works without an API key — XGBoost prediction, rule-based alerts, and SHAP analysis all run fully offline. Mistral is only needed for RAG Q&A and structured LLM explanations.

### Run

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501)

### Run with Docker

```bash
docker build -t medical-ai .
docker run -p 8501:8501 -e MISTRAL_API_KEY=your_key medical-ai
```

---

## 🗂️ Project Structure

```
medical_multiagent/
├── agents/
│   ├── agent1_data.py        # Data loading & preprocessing
│   ├── agent2_predict.py     # XGBoost classifier
│   ├── agent3_rag.py         # FAISS + Mistral RAG
│   ├── agent4_explain.py     # Mistral + Pydantic explainer
│   ├── agent5_alert.py       # Clinical alert engine
│   └── agent6_shap.py        # SHAP + K-Means clustering
├── orchestrator.py           # LangChain Router + memory
├── app.py                    # Streamlit dashboard
├── assets/
│   └── banner.png
├── data/                     # Auto-downloaded dataset & cached models
├── knowledge_base/           # Drop medical PDFs here for RAG
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 🖥️ Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Dashboard | Risk gauge, metric cards, clinical alerts in 3-column layout |
| 📊 SHAP Analysis | Feature importance bar chart, patient waterfall, dependency scatter |
| 📚 Medical RAG | Semantic search over FAISS knowledge base with Mistral answers |
| 💬 AI Chat | LangChain-orchestrated multi-agent chat with memory |
| 📈 Dataset | Statistics, class distribution, histograms, correlation heatmap |
| ℹ️ Project Info | Architecture diagram, agent timeline, roadmap |
| 👤 About | Author profile, tech stack, project description |

---

## 📊 Tech Stack

| Category | Tools |
|----------|-------|
| **ML / AI** | XGBoost, scikit-learn, SHAP, K-Means |
| **LLM / RAG** | Mistral API, LangChain, FAISS, HuggingFace Embeddings |
| **Data** | pandas, NumPy, Pima Indians Diabetes Dataset |
| **Interface** | Streamlit, Plotly |
| **DevOps** | Docker, python-dotenv, Pydantic v2 |

---

## 📚 Dataset

**Pima Indians Diabetes Dataset** — Smith et al., 1988
Source: [UCI Machine Learning Repository](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv)

- 768 patients (Pima Indian women, age ≥ 21)
- 8 clinical features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- Binary target: 0 (non-diabetic) / 1 (diabetic)
- Class prevalence: 34.9% positive cases

---

## 🏗️ Architecture

```
User Query / Patient Data
          │
          ▼
  orchestrator.py — LangChain Router
  ┌──────────────────────────────┐
  │  Mistral Intent Classifier   │
  │  ConversationBuffer Memory   │
  └──────────────────────────────┘
     │      │      │      │      │      │
     ▼      ▼      ▼      ▼      ▼      ▼
  Agent1  Agent2  Agent3  Agent4  Agent5  Agent6
  Data    XGBst   RAG    Expl.   Alert  SHAP+K
  pandas  XGBoost FAISS  Mistral Rules  SHAP
  sklearn         HuggF  Pydantic       KMeans
```

---

## 👥 Authors

| | Name | Role | Links |
|--|------|------|-------|
| 👤 | **Ahmed Almuharaq** | M1 IoT Student | [GitHub](https://github.com/AhmedAlmuharaq) · [LinkedIn](https://www.linkedin.com/in/almuharaqa/) |
| 👤 | **Malick Diop** | M1 IoT Student | Université Marie et Louis Pasteur |

**M1 Internet of Things — Université Marie et Louis Pasteur, Montbéliard**
**Academic Year: 2025–2026**
**Supervisor: Prof. cguyeux**

---

## 📄 License

This project is developed for academic purposes as part of the M1 IoT curriculum at Université Marie et Louis Pasteur.
