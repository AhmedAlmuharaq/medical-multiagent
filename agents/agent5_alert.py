from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional
import uuid


@dataclass
class MedicalAlert:
    alert_id: str
    timestamp: str
    patient_id: str
    risk_level: str
    probability: float
    alerts_list: List[str]
    immediate_action_required: bool
    recommended_tests: List[str]
    vital_concerns: List[str] = field(default_factory=list)
    medication_review_needed: bool = False


GLUCOSE_THRESHOLDS = {
    'hypoglycemia': 70,
    'normal_max': 100,
    'prediabetic': 126,
    'diabetic': 180,
    'critical': 250
}


def analyze_patient_vitals(patient_data: dict):
    alerts = []
    vital_concerns = []
    recommended_tests = []

    glucose = patient_data.get('Glucose', 0)
    bmi = patient_data.get('BMI', 0)
    bp = patient_data.get('BloodPressure', 0)
    insulin = patient_data.get('Insulin', 0)
    age = patient_data.get('Age', 0)
    dpf = patient_data.get('DiabetesPedigreeFunction', 0)
    pregnancies = patient_data.get('Pregnancies', 0)
    skin_thickness = patient_data.get('SkinThickness', 0)

    # Glucose alerts
    if glucose >= GLUCOSE_THRESHOLDS['critical']:
        alerts.append(f"CRITICAL: Glucose {glucose} mg/dL - Immediate intervention required")
        vital_concerns.append("Critically high blood glucose")
        recommended_tests.extend(["Emergency HbA1c", "Urine ketones test", "Metabolic panel"])
    elif glucose >= GLUCOSE_THRESHOLDS['diabetic']:
        alerts.append(f"HIGH GLUCOSE: {glucose} mg/dL exceeds diabetic threshold (180 mg/dL)")
        recommended_tests.append("HbA1c test")
        recommended_tests.append("Oral glucose tolerance test")
    elif glucose >= GLUCOSE_THRESHOLDS['prediabetic']:
        alerts.append(f"PREDIABETIC RANGE: Glucose {glucose} mg/dL (126-180 mg/dL range)")
        recommended_tests.append("Fasting glucose retest in 3 months")
    elif glucose < GLUCOSE_THRESHOLDS['hypoglycemia'] and glucose > 0:
        alerts.append(f"HYPOGLYCEMIA RISK: Glucose {glucose} mg/dL is below normal (70 mg/dL)")
        vital_concerns.append("Low blood glucose level")

    # BMI alerts
    if bmi >= 40:
        alerts.append(f"SEVERE OBESITY: BMI {bmi:.1f} (Class III - Morbid Obesity)")
        vital_concerns.append("Morbid obesity - significantly elevated diabetes risk")
        recommended_tests.append("Bariatric consultation")
    elif bmi >= 35:
        alerts.append(f"OBESITY CLASS II: BMI {bmi:.1f} - High metabolic risk")
        recommended_tests.append("Metabolic syndrome screening")
    elif bmi >= 30:
        alerts.append(f"OBESITY: BMI {bmi:.1f} - Elevated diabetes risk")
    elif bmi >= 25:
        alerts.append(f"OVERWEIGHT: BMI {bmi:.1f} - Monitor weight")

    # Blood pressure
    if bp >= 140:
        alerts.append(f"HYPERTENSION STAGE 2: Blood pressure {bp} mmHg - High cardiovascular risk")
        vital_concerns.append("Stage 2 hypertension")
        recommended_tests.extend(["Kidney function test", "Cardiac evaluation", "Lipid panel"])
    elif bp >= 130:
        alerts.append(f"HYPERTENSION STAGE 1: Blood pressure {bp} mmHg")
        recommended_tests.append("Cardiovascular risk assessment")
    elif bp >= 120:
        alerts.append(f"ELEVATED BP: Blood pressure {bp} mmHg - Prehypertension")

    # Insulin resistance
    if insulin > 300:
        alerts.append(f"SEVERE INSULIN RESISTANCE: Insulin {insulin} mu U/ml (normal: 2-25)")
        vital_concerns.append("Severe insulin resistance")
        recommended_tests.append("C-peptide test")
        recommended_tests.append("Insulin resistance index (HOMA-IR)")
    elif insulin > 150:
        alerts.append(f"HIGH INSULIN: {insulin} mu U/ml suggests insulin resistance")
        recommended_tests.append("Insulin resistance screening")

    # Age risk
    if age >= 65:
        alerts.append(f"ELDERLY PATIENT: Age {age} - Higher complication risk, adjust treatment targets")
        vital_concerns.append("Age-related increased risk")
        recommended_tests.extend(["Comprehensive geriatric assessment", "Cognitive function screening"])
    elif age >= 45:
        alerts.append(f"AGE RISK FACTOR: Age {age} - Routine diabetes screening recommended")
        recommended_tests.append("Annual diabetes screening")

    # Family history
    if dpf >= 1.0:
        alerts.append(f"STRONG FAMILY HISTORY: DPF {dpf:.2f} - High genetic risk")
        vital_concerns.append("Strong genetic predisposition to diabetes")
    elif dpf >= 0.5:
        alerts.append(f"MODERATE FAMILY HISTORY: DPF {dpf:.2f} - Genetic risk factor present")

    # Gestational diabetes history
    if pregnancies >= 5:
        alerts.append(f"MULTIPLE PREGNANCIES: {pregnancies} pregnancies - Consider gestational diabetes history")
        recommended_tests.append("Gestational diabetes screening if applicable")

    # Skin thickness / adiposity
    if skin_thickness > 35:
        alerts.append(f"HIGH ADIPOSITY: Skin thickness {skin_thickness} mm - Significant subcutaneous fat")

    # Standard recommended tests if none generated
    if not recommended_tests or len(recommended_tests) < 2:
        recommended_tests.extend(["Annual HbA1c", "Fasting glucose", "Blood pressure check"])

    # Deduplicate
    recommended_tests = list(dict.fromkeys(recommended_tests))

    return alerts, vital_concerns, recommended_tests


def run_alert_agent(prediction_result: dict, patient_data: dict = None) -> dict:
    prob = 0.0
    if prediction_result.get('patient_prediction'):
        prob = prediction_result['patient_prediction'].get('probability', 0.0)
    elif prediction_result.get('probability') is not None:
        prob = float(prediction_result.get('probability', 0.0))

    # Determine risk level from probability
    if prob >= 0.8:
        risk_level = "Critical"
        immediate_action = True
    elif prob >= 0.6:
        risk_level = "High"
        immediate_action = True
    elif prob >= 0.3:
        risk_level = "Medium"
        immediate_action = False
    else:
        risk_level = "Low"
        immediate_action = False

    alerts_list = [f"Diabetes Probability: {prob*100:.1f}% ({risk_level} Risk)"]
    vital_concerns = []
    recommended_tests = []

    if patient_data:
        vitals_alerts, vitals_concerns, vitals_tests = analyze_patient_vitals(patient_data)
        alerts_list.extend(vitals_alerts)
        vital_concerns.extend(vitals_concerns)
        recommended_tests.extend(vitals_tests)
    else:
        if risk_level == "Critical":
            alerts_list.append("Critical diabetes risk - Immediate specialist consultation required")
            recommended_tests = ["Emergency glucose test", "HbA1c", "Complete metabolic panel"]
        elif risk_level == "High":
            alerts_list.append("High diabetes risk - Medical evaluation within 1 week")
            recommended_tests = ["HbA1c", "Fasting glucose", "Lipid panel"]
        elif risk_level == "Medium":
            recommended_tests = ["Annual HbA1c", "Fasting glucose check"]
        else:
            recommended_tests = ["Annual screening recommended"]

    alert = MedicalAlert(
        alert_id=str(uuid.uuid4())[:8],
        timestamp=datetime.now().isoformat(),
        patient_id=f"PT-{str(uuid.uuid4())[:6].upper()}",
        risk_level=risk_level,
        probability=prob,
        alerts_list=alerts_list,
        immediate_action_required=immediate_action,
        recommended_tests=list(dict.fromkeys(recommended_tests)),
        vital_concerns=vital_concerns,
        medication_review_needed=risk_level in ["High", "Critical"]
    )

    result = {
        'alert_id': alert.alert_id,
        'timestamp': alert.timestamp,
        'patient_id': alert.patient_id,
        'risk_level': alert.risk_level,
        'probability': alert.probability,
        'alerts_list': alert.alerts_list,
        'immediate_action_required': alert.immediate_action_required,
        'recommended_tests': alert.recommended_tests,
        'vital_concerns': alert.vital_concerns,
        'medication_review_needed': alert.medication_review_needed
    }

    return result


if __name__ == "__main__":
    test_pred = {'patient_prediction': {'probability': 0.82}}
    test_patient = {
        'Glucose': 195, 'BMI': 38.5, 'Age': 58, 'BloodPressure': 145,
        'Insulin': 250, 'DiabetesPedigreeFunction': 1.2, 'Pregnancies': 3
    }
    result = run_alert_agent(test_pred, test_patient)
    print(f"Risk Level: {result['risk_level']}")
    print(f"Alerts: {result['alerts_list']}")
    print(f"Immediate Action: {result['immediate_action_required']}")
