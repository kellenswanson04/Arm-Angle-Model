import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# --- Step 1: Load Statcast training data ---
TRAINING_CSV = "mlb_arm_angle_training_2022_2026.csv"
train_data = pd.read_csv(TRAINING_CSV)


# --- Step 2: Feature Engineering & Preprocessing ---
def prepare_features(df):
    processed = df.copy()
    processed["abs_rel_x"] = processed["RelSide"].abs() * 12
    processed["rel_z"] = processed["RelHeight"] * 12
    processed["extension_inches"] = processed["Extension"] * 12
    processed["is_lh"] = (processed["PitcherThrows"] == "Left").astype(int)
    feature_cols = ["abs_rel_x", "rel_z", "extension_inches", "HeightInches", "is_lh"]
    return processed[feature_cols]


X = prepare_features(train_data)
y = train_data["savant_arm_angle"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(f"Model R² Score: {r2_score(y_test, predictions):.3f}")
print(f"RMSE (Degrees): {np.sqrt(mean_squared_error(y_test, predictions)):.2f}°")

joblib.dump(model, "arm-angle-model.pkl")
