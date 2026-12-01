import os
import pickle
import tempfile
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

CSV_PATH = "choman_weather.csv"
MODEL_PATH = "frost_model.pkl"
FROST_THRESHOLD_C = 0.0

FEATURES = [
    "month",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "relative_humidity_2m",
    "surface_pressure",
]


def train_and_save(csv_path: str = CSV_PATH, model_path: str = MODEL_PATH) -> float:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    df["month"] = df["date"].dt.month

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ئامانج: ئایا سبەی پلەی گەرمیی نزم لە 0 کەمتر دەبێت؟
    df["Frost_Tomorrow"] = (df["temperature_2m_min"].shift(-1) < FROST_THRESHOLD_C).astype(int)

    # لابردنی دوایین ڕیز کە داتای سبەی نییە، و پڕکردنەوەی بەتاڵییەکان بە شێوازی کاتی
    df = df.iloc[:-1].copy()
    df[FEATURES] = df[FEATURES].ffill().bfill()
    df = df.dropna(subset=FEATURES + ["Frost_Tomorrow"])

    X = df[FEATURES]
    y = df["Frost_Tomorrow"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"ڕێژەی وردی ڕاستەقینەی پێشبینیی سبەی (Accuracy): {acc * 100:.2f}%")

    bundle = {"model": model, "features": FEATURES}

    target_dir = os.path.dirname(os.path.abspath(model_path))
    fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, model_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    return float(acc)


if __name__ == "__main__":
    train_and_save()