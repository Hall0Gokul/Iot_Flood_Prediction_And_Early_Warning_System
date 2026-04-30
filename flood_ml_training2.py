"""
Flood Risk ML Training Pipeline (3-CLASS CORRECT VERSION)
Run: python flood_ml_training2.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score
import joblib
import warnings

warnings.filterwarnings('ignore')

LABEL_NAMES = ['NORMAL', 'WATCH', 'ALERT']


# ══════════════════════════════════════════════
# STEP 1: LOAD DATA
# ══════════════════════════════════════════════
def load_data():
    df = pd.read_csv("flood_dataset_2021_final.csv")

    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    return df


# ══════════════════════════════════════════════
# STEP 2: CONVERT TO 3-CLASS LABELS
# ══════════════════════════════════════════════
def create_3class_labels(df):
    """
    Converts binary flood_event into:
    0 = NORMAL
    1 = WATCH
    2 = ALERT
    """

    def label_row(row):
        # ALERT → actual flood happened
        if row["flood_event"] == 1:
            return 2

        # WATCH → risky conditions (no flood yet)
        if (
            row["water_level_m"] > 4 or
            row["rainfall_24h_mm"] > 10 or
            row["soil_moisture_pct"] > 75
        ):
            return 1

        return 0  # NORMAL

    df["flood_event"] = df.apply(label_row, axis=1)

    return df


# ══════════════════════════════════════════════
# STEP 3: INSPECT
# ══════════════════════════════════════════════
def inspect(df):
    print("=" * 55)
    print("DATASET OVERVIEW")
    print("=" * 55)

    print(f"Shape         : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Date range    : {df['timestamp'].min()} → {df['timestamp'].max()}")

    vc = df['flood_event'].value_counts().sort_index()

    for cls, name in enumerate(LABEL_NAMES):
        count = vc.get(cls, 0)
        print(f"{name:8s} (class {cls}) : {count} ({count/len(df)*100:.1f}%)")

    return df


# ══════════════════════════════════════════════
# STEP 4: FEATURE ENGINEERING
# ══════════════════════════════════════════════
def engineer_features(df):
    df = df.copy()

    df['discharge_m3s'] = df['water_level_m'] * df['flow_velocity_ms']

    df['rainfall_72h_mm'] = df['rainfall_24h_mm'].rolling(3, min_periods=1).sum()
    df['water_level_change'] = df['water_level_m'].diff().fillna(0)
    df['turbidity_spike'] = df['turbidity_ntu'].diff().fillna(0)
    df['soil_saturated'] = (df['soil_moisture_pct'] > 85).astype(int)

    df['water_level_lag1'] = df['water_level_m'].shift(1)
    df['rainfall_lag1'] = df['rainfall_24h_mm'].shift(1)
    df['discharge_lag1'] = df['discharge_m3s'].shift(1)

    df = df.fillna(0)

    return df


# ══════════════════════════════════════════════
# STEP 5: SPLIT (TIME-BASED)
# ══════════════════════════════════════════════
FEATURE_COLS = [
    'water_level_m', 'rainfall_24h_mm', 'soil_moisture_pct',
    'flow_velocity_ms', 'turbidity_ntu', 'discharge_m3s',
    'rainfall_72h_mm', 'water_level_change', 'turbidity_spike',
    'soil_saturated', 'water_level_lag1', 'rainfall_lag1', 'discharge_lag1',
]


def preprocess(df):
    df = df.dropna(subset=FEATURE_COLS + ['flood_event'])

    split_idx = int(len(df) * 0.8)

    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]

    X_train = train[FEATURE_COLS]
    y_train = train['flood_event']

    X_test = test[FEATURE_COLS]
    y_test = test['flood_event']

    return X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════
# STEP 6: TRAIN
# ══════════════════════════════════════════════
def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    cv = cross_val_score(model, X_train, y_train, cv=5, scoring='f1_macro')
    print(f"\n✓ CV F1-macro: {cv.mean():.3f} ± {cv.std():.3f}")

    return model


# ══════════════════════════════════════════════
# STEP 7: EVALUATE (SAFE)
# ══════════════════════════════════════════════
def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)

    labels_present = np.unique(y_test)

    print("\nClassification report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=labels_present,
        target_names=[LABEL_NAMES[i] for i in labels_present],
        zero_division=0
    ))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=[LABEL_NAMES[i] for i in labels_present]
    )

    plt.title("Flood Risk – Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    print("Confusion matrix saved")


# ══════════════════════════════════════════════
# STEP 8: SAVE
# ══════════════════════════════════════════════
def save_model(model):
    joblib.dump({
        'model': model,
        'features': FEATURE_COLS
    }, "flood_model.joblib")

    print("\n✅ Model saved as flood_model.joblib")


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
if __name__ == "__main__":
    print("FLOOD ML TRAINING (3-CLASS)\n")

    df = load_data()
    df = create_3class_labels(df)
    df = inspect(df)
    df = engineer_features(df)

    X_train, X_test, y_train, y_test = preprocess(df)

    model = train_model(X_train, y_train)
    evaluate(model, X_test, y_test)

    save_model(model)

    print("\n🚀 DONE — 3-class model ready!")