import pandas as pd
import numpy as np
from pathlib import Path
import requests
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).parent.parent / "data"
DATASET_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"
DATASET_PATH = DATA_DIR / "pima_diabetes.csv"
COLUMNS = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']


def download_dataset():
    DATA_DIR.mkdir(exist_ok=True)
    if not DATASET_PATH.exists():
        print("Downloading Pima Diabetes dataset...")
        response = requests.get(DATASET_URL)
        with open(DATASET_PATH, 'w') as f:
            f.write(response.text)
        print(f"Dataset saved to {DATASET_PATH}")


def run_data_agent() -> dict:
    download_dataset()
    df = pd.read_csv(DATASET_PATH, header=None, names=COLUMNS)

    # Replace 0s with NaN for physiological columns where 0 is impossible
    zero_not_accepted = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in zero_not_accepted:
        df[col] = df[col].replace(0, np.nan)

    # Fill NaN with median
    processed_df = df.copy()
    for col in zero_not_accepted:
        processed_df[col] = processed_df[col].fillna(processed_df[col].median())

    # Features and labels
    feature_names = [c for c in COLUMNS if c != 'Outcome']
    X = processed_df[feature_names].values
    y = processed_df['Outcome'].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return {
        'raw_df': df,
        'processed_df': processed_df,
        'X_scaled': X_scaled,
        'X_raw': X,
        'y': y,
        'feature_names': feature_names,
        'scaler': scaler,
        'shape': X_scaled.shape,
        'class_distribution': {'diabetic': int(y.sum()), 'non_diabetic': int((y == 0).sum())}
    }


if __name__ == "__main__":
    result = run_data_agent()
    print(f"Dataset loaded: {result['shape']}")
    print(f"Class distribution: {result['class_distribution']}")
