import os
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_mistralai import ChatMistralAI


class DiabetesExplanation(BaseModel):
    risk_level: str = Field(description="Risk level: Low, Medium, High, or Critical")
    probability_percentage: float = Field(description="Probability percentage 0-100")
    key_risk_factors: List[str] = Field(description="List of key risk factors identified")
    recommendations: List[str] = Field(description="List of medical recommendations")
    medical_summary: str = Field(description="Brief medical summary of the patient's condition")
    lifestyle_changes: List[str] = Field(description="Recommended lifestyle changes")
    follow_up_required: bool = Field(description="Whether immediate follow-up is required")


def get_risk_level(probability: float) -> str:
    if probability < 0.3:
        return "Low"
    elif probability < 0.6:
        return "Medium"
    elif probability < 0.8:
        return "High"
    else:
        return "Critical"


def generate_fallback_explanation(prediction_result: dict, patient_data: dict = None) -> DiabetesExplanation:
    prob = 0.0
    if prediction_result.get('patient_prediction'):
        prob = prediction_result['patient_prediction'].get('probability', 0.0)
    elif prediction_result.get('probability') is not None:
        prob = prediction_result['probability']

    risk_level = get_risk_level(prob)

    key_factors = []
    recommendations = []
    lifestyle_changes = []

    if patient_data:
        if patient_data.get('Glucose', 0) > 140:
            key_factors.append(f"High fasting glucose: {patient_data['Glucose']} mg/dL")
        if patient_data.get('BMI', 0) > 30:
            key_factors.append(f"Obesity - BMI: {patient_data['BMI']:.1f}")
        if patient_data.get('Age', 0) > 45:
            key_factors.append(f"Age risk factor: {patient_data['Age']} years")
        if patient_data.get('BloodPressure', 0) > 90:
            key_factors.append(f"Elevated blood pressure: {patient_data['BloodPressure']} mmHg")
        if patient_data.get('DiabetesPedigreeFunction', 0) > 0.5:
            key_factors.append(f"Strong family history (DPF: {patient_data['DiabetesPedigreeFunction']:.2f})")
        if patient_data.get('Insulin', 0) > 200:
            key_factors.append(f"High insulin levels: {patient_data['Insulin']} mu U/ml")

    if not key_factors:
        key_factors = ["Probability-based assessment", f"Risk score: {prob*100:.1f}%"]

    if risk_level in ["High", "Critical"]:
        recommendations = [
            "Schedule HbA1c blood test immediately",
            "Fasting glucose tolerance test recommended",
            "Consult endocrinologist",
            "Monitor blood pressure regularly",
            "Lipid panel and kidney function tests"
        ]
        lifestyle_changes = [
            "Adopt Mediterranean or low-glycemic diet",
            "150+ minutes of moderate exercise weekly",
            "Reduce processed sugar and refined carbs",
            "Target 5-10% body weight reduction if overweight",
            "Monitor blood glucose daily"
        ]
    elif risk_level == "Medium":
        recommendations = [
            "Annual HbA1c screening",
            "Regular blood pressure monitoring",
            "Nutritional counseling",
            "Increase physical activity"
        ]
        lifestyle_changes = [
            "Reduce portion sizes",
            "Increase vegetable intake",
            "30 minutes of walking daily",
            "Limit alcohol consumption",
            "Regular sleep schedule (7-9 hours)"
        ]
    else:
        recommendations = [
            "Maintain regular annual health check-ups",
            "Continue healthy lifestyle",
            "Monitor weight annually"
        ]
        lifestyle_changes = [
            "Continue balanced diet",
            "Regular physical activity",
            "Annual diabetes screening"
        ]

    return DiabetesExplanation(
        risk_level=risk_level,
        probability_percentage=round(prob * 100, 1),
        key_risk_factors=key_factors,
        recommendations=recommendations,
        medical_summary=(
            f"Patient assessment indicates {risk_level.lower()} risk of diabetes with "
            f"{prob*100:.1f}% probability. "
            f"{'Immediate medical consultation recommended.' if risk_level in ['High', 'Critical'] else 'Regular monitoring advised.'}"
        ),
        lifestyle_changes=lifestyle_changes,
        follow_up_required=risk_level in ["High", "Critical"]
    )


def run_explain_agent(prediction_result: dict, patient_data: dict = None) -> dict:
    api_key = os.getenv("MISTRAL_API_KEY", "")

    prob = 0.0
    if prediction_result.get('patient_prediction'):
        prob = prediction_result['patient_prediction'].get('probability', 0.0)
    elif prediction_result.get('probability') is not None:
        prob = prediction_result.get('probability', 0.0)

    risk_level = get_risk_level(prob)

    if api_key:
        try:
            llm = ChatMistralAI(api_key=api_key, model="mistral-small-latest", temperature=0)
            structured_llm = llm.with_structured_output(DiabetesExplanation)

            patient_info = ""
            if patient_data:
                patient_info = f"""
Patient vitals:
- Pregnancies: {patient_data.get('Pregnancies', 'N/A')}
- Glucose: {patient_data.get('Glucose', 'N/A')} mg/dL
- Blood Pressure: {patient_data.get('BloodPressure', 'N/A')} mmHg
- Skin Thickness: {patient_data.get('SkinThickness', 'N/A')} mm
- Insulin: {patient_data.get('Insulin', 'N/A')} mu U/ml
- BMI: {patient_data.get('BMI', 'N/A')}
- Diabetes Pedigree Function: {patient_data.get('DiabetesPedigreeFunction', 'N/A')}
- Age: {patient_data.get('Age', 'N/A')} years
"""

            prompt = f"""You are a medical AI assistant. Analyze this diabetes prediction and provide a structured medical explanation.

Prediction: {'Diabetic' if prob > 0.5 else 'Non-Diabetic'}
Probability: {prob*100:.1f}%
Risk Level: {risk_level}
Model Accuracy: {prediction_result.get('test_accuracy', 0)*100:.1f}%
{patient_info}

Provide a comprehensive medical explanation with risk factors, recommendations, and lifestyle guidance."""

            explanation = structured_llm.invoke(prompt)
            return explanation.model_dump()
        except Exception as e:
            print(f"Mistral API error: {e}. Using fallback explanation.")

    # Fallback
    explanation = generate_fallback_explanation(prediction_result, patient_data)
    return explanation.model_dump()


if __name__ == "__main__":
    test_pred = {'patient_prediction': {'probability': 0.75, 'prediction': 1}}
    test_patient = {'Glucose': 160, 'BMI': 32.5, 'Age': 50, 'BloodPressure': 85}
    result = run_explain_agent(test_pred, test_patient)
    print(result)
