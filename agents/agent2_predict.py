import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import joblib
from agents.agent1_data import run_data_agent

DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_PATH = DATA_DIR / "xgb_model.json"
SCALER_PATH = DATA_DIR / "scaler.joblib"


def train_model(X_train, y_train):
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )
    model.fit(X_train, y_train)
    DATA_DIR.mkdir(exist_ok=True)
    model.save_model(str(MODEL_PATH))
    return model


def load_or_train_model(X_train, y_train):
    if MODEL_PATH.exists():
        model = xgb.XGBClassifier()
        model.load_model(str(MODEL_PATH))
        return model
    return train_model(X_train, y_train)


def run_predict_agent(patient_data: dict = None) -> dict:
    data_result = run_data_agent()
    X_scaled = data_result['X_scaled']
    y = data_result['y']
    scaler = data_result['scaler']
    feature_names = data_result['feature_names']

    # Save scaler
    DATA_DIR.mkdir(exist_ok=True)
    joblib.dump(scaler, str(SCALER_PATH))

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    model = load_or_train_model(X_train, y_train)

    # Evaluate on test set
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Non-Diabetic', 'Diabetic'])

    # Predict for individual patient if provided
    patient_prediction = None
    if patient_data:
        patient_array = np.array([[patient_data.get(f, 0) for f in feature_names]])
        patient_scaled = scaler.transform(patient_array)
        pred = model.predict(patient_scaled)[0]
        prob = model.predict_proba(patient_scaled)[0][1]
        patient_prediction = {
            'prediction': int(pred),
            'probability': float(prob),
            'label': 'Diabetic' if pred == 1 else 'Non-Diabetic',
            'patient_data': patient_data,
            'scaled_features': patient_scaled.tolist()
        }

    return {
        'model': model,
        'test_accuracy': float(accuracy),
        'report': report,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'X_test': X_test,
        'X_train': X_train,
        'y_train': y_train,
        'feature_names': feature_names,
        'scaler': scaler,
        'patient_prediction': patient_prediction,
        'prediction': int(patient_prediction['prediction']) if patient_prediction else None,
        'probability': float(patient_prediction['probability']) if patient_prediction else None
    }


if __name__ == "__main__":
    result = run_predict_agent()
    print(f"Model Accuracy: {result['test_accuracy']:.4f}")
    print(result['report'])
