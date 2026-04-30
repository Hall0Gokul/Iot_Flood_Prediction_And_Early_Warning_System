import pandas as pd
import joblib
from collections import deque

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
_saved = joblib.load("flood_model.joblib")
_model = _saved["model"]
_FEATURE_COLS = _saved["features"]

_ALERT_LABELS = {0: "NORMAL", 1: "WATCH", 2: "ALERT"}

# ─────────────────────────────────────────────
# SIMPLE MEMORY (last 3 rainfall values)
# ─────────────────────────────────────────────
rain_history = deque(maxlen=3)


# ─────────────────────────────────────────────
# PREDICTION FUNCTION
# ─────────────────────────────────────────────
def predict_flood(
    water_level_m: float,
    rainfall_24h_mm: float,
    soil_moisture_pct: float,
    flow_velocity_ms: float,
    turbidity_ntu: float,
) -> dict:

    # ── Update rainfall history ──
    rain_history.append(rainfall_24h_mm)

    # Use real rolling sum if possible
    rainfall_72h = sum(rain_history)

    # ── Feature engineering (same as training) ──
    discharge = water_level_m * flow_velocity_ms
    water_level_change = 0.0
    turbidity_spike = 0.0
    soil_saturated = int(soil_moisture_pct > 85)

    water_level_lag1 = water_level_m
    rainfall_lag1 = rainfall_24h_mm
    discharge_lag1 = discharge

    # ── Build dataframe ──
    row = pd.DataFrame([[
        water_level_m,
        rainfall_24h_mm,
        soil_moisture_pct,
        flow_velocity_ms,
        turbidity_ntu,
        discharge,
        rainfall_72h,
        water_level_change,
        turbidity_spike,
        soil_saturated,
        water_level_lag1,
        rainfall_lag1,
        discharge_lag1,
    ]], columns=_FEATURE_COLS)

    # ── Prediction ──
    class_id = int(_model.predict(row)[0])
    probs = _model.predict_proba(row)[0]
    classes = _model.classes_

    # ── Safe probability mapping ──
    prob_dict = {0: 0.0, 1: 0.0, 2: 0.0}

    for i, cls in enumerate(classes):
        prob_dict[int(cls)] = float(probs[i])

    # ── Output ──
    return {
        "alert_level": _ALERT_LABELS[class_id],
        "class_id": class_id,
        "probabilities": {
            "NORMAL": round(prob_dict[0], 4),
            "WATCH":  round(prob_dict[1], 4),
            "ALERT":  round(prob_dict[2], 4),
        },
    }


# ─────────────────────────────────────────────
# DEMO RUN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    cases = [
        dict(water_level_m=0.8,  rainfall_24h_mm=1.5,  soil_moisture_pct=42.0,
             flow_velocity_ms=0.6, turbidity_ntu=110),

        dict(water_level_m=6.5,  rainfall_24h_mm=14.0, soil_moisture_pct=74.0,
             flow_velocity_ms=1.8, turbidity_ntu=390),

        dict(water_level_m=35.0, rainfall_24h_mm=32.0, soil_moisture_pct=91.0,
             flow_velocity_ms=3.5, turbidity_ntu=720),
    ]

    for tc in cases:
        r = predict_flood(**tc)

        print(
            f"WL={tc['water_level_m']:5.1f}m  "
            f"Rain={tc['rainfall_24h_mm']:5.1f}mm  "
            f"Soil={tc['soil_moisture_pct']}%  "
            f"→ {r['alert_level']:6s}  "
            f"P={r['probabilities']}"
        )