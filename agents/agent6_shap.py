import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import shap
from agents.agent1_data import run_data_agent
from agents.agent2_predict import run_predict_agent

_cached_shap_data = None


def run_shap_agent(patient_data: dict = None) -> dict:
    global _cached_shap_data

    predict_result = run_predict_agent(patient_data)
    data_result = run_data_agent()

    model = predict_result['model']
    X_scaled = data_result['X_scaled']
    X_test = predict_result['X_test']
    feature_names = predict_result['feature_names']
    scaler = predict_result['scaler']

    # K-Means clustering
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    cluster_centers = kmeans.cluster_centers_

    # SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Handle binary classification shap output
    if isinstance(shap_values, list):
        shap_values_class1 = shap_values[1]
    else:
        shap_values_class1 = shap_values

    # Feature importance from SHAP
    mean_shap = np.abs(shap_values_class1).mean(axis=0)
    feature_importance = {name: float(val) for name, val in zip(feature_names, mean_shap)}
    feature_importance_sorted = dict(
        sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    )

    # Base value
    expected_value = explainer.expected_value
    if isinstance(expected_value, (list, np.ndarray)):
        base_value = float(expected_value[1]) if len(expected_value) > 1 else float(expected_value[0])
    else:
        base_value = float(expected_value)

    # Patient-specific SHAP
    patient_shap_values = None
    patient_cluster = None

    if patient_data:
        patient_array = np.array([[patient_data.get(f, 0) for f in feature_names]])
        patient_scaled = scaler.transform(patient_array)
        p_shap = explainer.shap_values(patient_scaled)
        if isinstance(p_shap, list):
            patient_shap_values = p_shap[1][0].tolist()
        else:
            patient_shap_values = p_shap[0].tolist()
        patient_cluster = int(kmeans.predict(patient_scaled)[0])

    # Cache for plot data
    _cached_shap_data = {
        'shap_values': shap_values_class1,
        'feature_names': feature_names,
        'X_test': X_test,
        'feature_importance': feature_importance_sorted,
        'base_value': base_value
    }

    return {
        'shap_values': (
            shap_values_class1.tolist()
            if hasattr(shap_values_class1, 'tolist')
            else shap_values_class1
        ),
        'feature_names': feature_names,
        'feature_importance': feature_importance_sorted,
        'cluster_label': patient_cluster,
        'cluster_centers': cluster_centers.tolist(),
        'shap_base_value': base_value,
        'patient_shap_values': patient_shap_values,
        'kmeans_labels': cluster_labels.tolist()
    }


def get_shap_plot_data() -> dict:
    global _cached_shap_data

    if _cached_shap_data is None:
        result = run_shap_agent()
        _cached_shap_data = {
            'shap_values': np.array(result['shap_values']),
            'feature_names': result['feature_names'],
            'feature_importance': result['feature_importance'],
            'X_test': None
        }

    shap_vals = _cached_shap_data['shap_values']
    feature_names = _cached_shap_data['feature_names']
    X_test = _cached_shap_data.get('X_test')
    feature_importance = _cached_shap_data.get('feature_importance', {})

    # Top feature for scatter plot
    top_feature = list(feature_importance.keys())[0] if feature_importance else feature_names[0]
    top_idx = feature_names.index(top_feature) if top_feature in feature_names else 0

    shap_arr = np.array(shap_vals) if not isinstance(shap_vals, np.ndarray) else shap_vals

    scatter_data = {
        'feature_name': top_feature,
        'shap_values': (
            shap_arr[:, top_idx].tolist()
            if shap_arr.ndim == 2 and shap_arr.shape[1] > top_idx
            else []
        ),
        'feature_values': (
            X_test[:, top_idx].tolist()
            if X_test is not None and hasattr(X_test, '__len__') and len(X_test) > 0
            else []
        )
    }

    return {
        'feature_importance': feature_importance,
        'scatter_data': scatter_data,
        'feature_names': feature_names
    }


if __name__ == "__main__":
    result = run_shap_agent()
    print("Feature Importance (SHAP):")
    for feat, val in list(result['feature_importance'].items())[:5]:
        print(f"  {feat}: {val:.4f}")
