import os
from typing import Optional
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage

class ConversationBufferMemory:
    """Simple drop-in replacement since langchain.memory moved in newer versions."""
    def __init__(self, return_messages=True):
        self.chat_memory = self
        self.messages = []
    def add_user_message(self, msg):
        self.messages.append(HumanMessage(content=msg))
    def add_ai_message(self, msg):
        self.messages.append(AIMessage(content=msg))
    def clear(self):
        self.messages = []

from agents.agent1_data import run_data_agent
from agents.agent2_predict import run_predict_agent
from agents.agent3_rag import run_rag_agent
from agents.agent4_explain import run_explain_agent
from agents.agent5_alert import run_alert_agent
from agents.agent6_shap import run_shap_agent

INTENT_SYSTEM_PROMPT = """You are a medical AI routing assistant. Classify the user query into one of these categories:
- data: questions about dataset, data loading, preprocessing, statistics
- predict: requests to predict, diagnose, classify diabetes for a patient
- rag: questions about medical knowledge, disease information, treatments, symptoms
- explain: requests for explanation, summary, or report of a prediction
- alert: questions about risk, alerts, warnings, critical values
- shap: questions about feature importance, SHAP values, model explainability, clustering

Return ONLY the category name, nothing else."""


class MedicalOrchestrator:
    def __init__(self):
        self.memory = ConversationBufferMemory(return_messages=True)
        self.api_key = os.getenv("MISTRAL_API_KEY", "")

        if self.api_key:
            self.llm = ChatMistralAI(api_key=self.api_key, model="mistral-small-latest", temperature=0)
        else:
            self.llm = None

        self.agents = {
            'data': run_data_agent,
            'predict': run_predict_agent,
            'rag': run_rag_agent,
            'explain': run_explain_agent,
            'alert': run_alert_agent,
            'shap': run_shap_agent
        }

        self.intent_keywords = {
            'data': ['dataset', 'data', 'load', 'preprocess', 'statistics', 'pima', 'csv'],
            'predict': ['predict', 'diagnose', 'classify', 'diabetes', 'prediction', 'risk', 'test'],
            'rag': ['what is', 'what are', 'explain', 'how does', 'treatment', 'symptom',
                    'knowledge', 'medical', 'information', 'about'],
            'explain': ['explain', 'summary', 'report', 'analyze', 'interpretation', 'describe'],
            'alert': ['alert', 'warning', 'critical', 'urgent', 'danger', 'threshold'],
            'shap': ['shap', 'feature', 'importance', 'cluster', 'explainability', 'interpret']
        }

    def classify_intent(self, query: str) -> str:
        query_lower = query.lower()

        if self.llm:
            try:
                messages = [
                    {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                    {"role": "user", "content": query}
                ]
                response = self.llm.invoke(messages)
                intent = response.content.strip().lower()
                if intent in self.agents:
                    return intent
            except Exception:
                pass

        # Keyword fallback
        scores = {intent: 0 for intent in self.agents}
        for intent, keywords in self.intent_keywords.items():
            for kw in keywords:
                if kw in query_lower:
                    scores[intent] += 1

        best_intent = max(scores, key=scores.get)
        if scores[best_intent] == 0:
            return 'predict'
        return best_intent

    def run(self, query: str, patient_data: dict = None) -> dict:
        self.memory.chat_memory.add_user_message(query)

        intent = self.classify_intent(query)
        result = {'intent': intent, 'query': query}

        try:
            if intent == 'data':
                agent_result = run_data_agent()
                result['response'] = (
                    f"Dataset loaded: {agent_result['shape'][0]} patients, "
                    f"{agent_result['shape'][1]} features. "
                    f"Class distribution: {agent_result['class_distribution']}"
                )
                result['data'] = {
                    'shape': agent_result['shape'],
                    'class_distribution': agent_result['class_distribution']
                }

            elif intent == 'predict':
                pred_result = run_predict_agent(patient_data)
                alert_result = run_alert_agent(pred_result, patient_data)
                explain_result = run_explain_agent(pred_result, patient_data)

                if patient_data and pred_result.get('patient_prediction'):
                    pp = pred_result['patient_prediction']
                    result['response'] = (
                        f"Patient prediction: {'Diabetic' if pp['prediction'] == 1 else 'Non-Diabetic'} "
                        f"(Probability: {pp['probability']*100:.1f}%, Risk: {alert_result['risk_level']})"
                    )
                else:
                    result['response'] = f"Model trained. Test accuracy: {pred_result['test_accuracy']*100:.1f}%"

                result['prediction'] = pred_result
                result['alert'] = alert_result
                result['explanation'] = explain_result

            elif intent == 'rag':
                rag_result = run_rag_agent(query)
                result['response'] = rag_result.get('answer', 'No answer found')
                result['rag'] = rag_result

            elif intent == 'explain':
                if patient_data:
                    pred_result = run_predict_agent(patient_data)
                    explain_result = run_explain_agent(pred_result, patient_data)
                    result['response'] = explain_result.get('medical_summary', 'Explanation generated')
                    result['explanation'] = explain_result
                else:
                    rag_result = run_rag_agent(query)
                    result['response'] = rag_result.get('answer', 'Please provide patient data for explanation')
                    result['rag'] = rag_result

            elif intent == 'alert':
                if patient_data:
                    pred_result = run_predict_agent(patient_data)
                    alert_result = run_alert_agent(pred_result, patient_data)
                    result['response'] = (
                        f"Risk Level: {alert_result['risk_level']}. "
                        f"{len(alert_result['alerts_list'])} alerts generated."
                    )
                    result['alert'] = alert_result
                else:
                    result['response'] = "Please provide patient data to generate alerts"

            elif intent == 'shap':
                shap_result = run_shap_agent(patient_data)
                top_features = list(shap_result['feature_importance'].items())[:3]
                feat_str = ", ".join([f"{k}: {v:.3f}" for k, v in top_features])
                result['response'] = (
                    f"Top SHAP features: {feat_str}. "
                    f"Patient cluster: {shap_result.get('cluster_label', 'N/A')}"
                )
                result['shap'] = {k: v for k, v in shap_result.items() if k != 'shap_values'}

        except Exception as e:
            result['response'] = f"Error processing {intent} request: {str(e)}"
            result['error'] = str(e)

        self.memory.chat_memory.add_ai_message(result.get('response', 'Processing complete'))
        return result

    def get_conversation_history(self) -> list:
        messages = self.memory.chat_memory.messages
        history = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                history.append({'role': 'user', 'content': msg.content})
            elif isinstance(msg, AIMessage):
                history.append({'role': 'assistant', 'content': msg.content})
        return history

    def clear_memory(self):
        self.memory.clear()


if __name__ == "__main__":
    orchestrator = MedicalOrchestrator()
    result = orchestrator.run("What are the main risk factors for diabetes?")
    print(result['response'])
