import os
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from tensorflow import keras

st.set_page_config(
    page_title="Choman Frost & Apple AI",
    page_icon="🍎",
    layout="wide",
)

CHOMAN_LAT = 36.636
CHOMAN_LON = 44.864

WEATHER_CSV = Path("choman_weather.csv")
FROST_MODEL_PATH = Path("frost_model.pkl")

LEAF_MODEL_PATH = Path("leaf_model.keras")
LEAF_CLASSES_PATH = Path("leaf_classes.txt")

FRUIT_MODEL_PATH = Path("fruit_model.keras")
FRUIT_CLASSES_PATH = Path("fruit_classes.txt")

IMG_SIZE = (160, 160)
REQUIRED_COLS = ["time", "temp_c", "humidity", "wind_kmh", "precip_mm", "frost_risk"]
FROST_FEATURES = ["temp_c", "humidity", "wind_kmh", "precip_mm"]


def _atomic_write_text(path: Path, text: str) -> None:
    target_dir = path.parent.resolve()
    fd, tmp_path = tempfile.mkstemp(dir=str(target_dir), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp_path, str(path))
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _atomic_save_joblib(obj, path: Path) -> None:
    target_dir = path.parent.resolve()
    fd, tmp_path = tempfile.mkstemp(dir=str(target_dir), suffix=".joblib")
    os.close(fd)
    try:
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, str(path))
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _extract_frost_estimator(loaded_obj):
    if loaded_obj is None:
        return None
    if hasattr(loaded_obj, "predict"):
        return loaded_obj
    if isinstance(loaded_obj, dict):
        for key in ("model", "clf", "classifier", "estimator", "frost_model"):
            val = loaded_obj.get(key)
            if hasattr(val, "predict"):
                return val
        for val in loaded_obj.values():
            if hasattr(val, "predict"):
                return val
    return None


def _normalize_weather_df(raw_df: pd.DataFrame) -> pd.DataFrame | None:
    if raw_df is None or raw_df.empty:
        return None

    df = raw_df.copy()
    col_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in {"time", "date", "datetime", "timestamp"}:
            col_map[c] = "time"
        elif cl in {"temp_c", "temperature_2m", "temp", "temperature", "t2m"}:
            col_map[c] = "temp_c"
        elif cl in {"humidity", "relative_humidity_2m", "rh", "hum"}:
            col_map[c] = "humidity"
        elif cl in {"wind_kmh", "wind_speed_10m", "wind", "wind_speed"}:
            col_map[c] = "wind_kmh"
        elif cl in {"precip_mm", "precipitation", "precip", "rain"}:
            col_map[c] = "precip_mm"
        elif cl in {"frost_risk", "frost", "label", "target"}:
            col_map[c] = "frost_risk"

    df = df.rename(columns=col_map)
    if "temp_c" not in df.columns:
        return None

    if "time" not in df.columns:
        df["time"] = [f"Row {i + 1}" for i in range(len(df))]
    if "humidity" not in df.columns:
        df["humidity"] = 70.0
    if "wind_kmh" not in df.columns:
        df["wind_kmh"] = 6.0
    if "precip_mm" not in df.columns:
        df["precip_mm"] = 0.0

    for num_col in ["temp_c", "humidity", "wind_kmh", "precip_mm"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    df = df.dropna(subset=["temp_c"]).reset_index(drop=True)
    if df.empty:
        return None

    df["humidity"] = df["humidity"].ffill().bfill().fillna(70.0)
    df["wind_kmh"] = df["wind_kmh"].ffill().bfill().fillna(6.0)
    df["precip_mm"] = df["precip_mm"].ffill().bfill().fillna(0.0)
    df["frost_risk"] = (df["temp_c"] <= 1.0).astype(int)
    return df[REQUIRED_COLS]


def _fetch_choman_weather() -> pd.DataFrame:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": CHOMAN_LAT,
        "longitude": CHOMAN_LON,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
        "past_days": 7,
        "forecast_days": 3,
        "timezone": "Asia/Baghdad",
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]

    df = pd.DataFrame(
        {
            "time": hourly["time"],
            "temp_c": hourly["temperature_2m"],
            "humidity": hourly["relative_humidity_2m"],
            "wind_kmh": hourly["wind_speed_10m"],
            "precip_mm": hourly["precipitation"],
        }
    )
    df["frost_risk"] = (df["temp_c"] <= 1.0).astype(int)
    return df[REQUIRED_COLS]


def _train_and_save_frost_model(df: pd.DataFrame):
    clean = df.dropna(subset=FROST_FEATURES + ["frost_risk"]).copy()
    if len(clean) < 10 or clean["frost_risk"].nunique() < 2:
        synth = pd.DataFrame(
            {
                "temp_c": [-4.0, -2.0, -0.5, 0.5, 1.0, 2.5, 5.0, 9.0, 14.0, 18.0, -3.0, 0.0, 4.0, 12.0],
                "humidity": [88, 85, 82, 78, 75, 70, 65, 55, 50, 45, 86, 80, 68, 52],
                "wind_kmh": [4, 6, 5, 8, 7, 10, 12, 14, 15, 11, 5, 6, 9, 13],
                "precip_mm": [0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        )
        synth["frost_risk"] = (synth["temp_c"] <= 1.0).astype(int)
        X = synth[FROST_FEATURES]
        y = synth["frost_risk"]
    else:
        X = clean[FROST_FEATURES]
        y = clean["frost_risk"]

    clf = RandomForestClassifier(n_estimators=120, random_state=42)
    clf.fit(X, y)
    _atomic_save_joblib(clf, FROST_MODEL_PATH)
    return clf


def _predict_frost(model, weather_df: pd.DataFrame):
    X_df = weather_df[FROST_FEATURES].ffill().bfill()
    try:
        expected_n = getattr(model, "n_features_in_", len(FROST_FEATURES))
        if int(expected_n) != len(FROST_FEATURES):
            model = _train_and_save_frost_model(weather_df)
        preds = model.predict(X_df)
        probs = model.predict_proba(X_df)[:, 1] if hasattr(model, "predict_proba") else preds.astype(float)
        return model, np.asarray(preds), np.asarray(probs, dtype=float)
    except ValueError:
        retrained = _train_and_save_frost_model(weather_df)
        preds = retrained.predict(X_df)
        probs = retrained.predict_proba(X_df)[:, 1] if hasattr(retrained, "predict_proba") else preds.astype(float)
        return retrained, np.asarray(preds), np.asarray(probs, dtype=float)


@st.cache_resource
def load_frost_assets():
    df = None
    if WEATHER_CSV.exists():
        try:
            raw_df = pd.read_csv(WEATHER_CSV)
            df = _normalize_weather_df(raw_df)
        except Exception:
            df = None

    if df is None:
        try:
            df = _fetch_choman_weather()
            _atomic_write_text(WEATHER_CSV, df.to_csv(index=False))
        except Exception:
            df = pd.DataFrame(
                {
                    "time": ["Now"],
                    "temp_c": [4.0],
                    "humidity": [70.0],
                    "wind_kmh": [6.0],
                    "precip_mm": [0.0],
                    "frost_risk": [0],
                }
            )

    model = None
    if FROST_MODEL_PATH.exists():
        try:
            loaded = joblib.load(FROST_MODEL_PATH)
            model = _extract_frost_estimator(loaded)
        except Exception:
            model = None

    if model is None:
        model = _train_and_save_frost_model(df)

    return df, model


@st.cache_resource
def load_leaf_model():
    if not LEAF_MODEL_PATH.exists():
        return None, []
    model = keras.models.load_model(LEAF_MODEL_PATH)
    if LEAF_CLASSES_PATH.exists():
        classes = [
            line.strip()
            for line in LEAF_CLASSES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        classes = []
    return model, classes


@st.cache_resource
def load_fruit_model():
    if not FRUIT_MODEL_PATH.exists():
        return None, ["Fresh_Apple", "Rotten_Apple"]
    model = keras.models.load_model(FRUIT_MODEL_PATH)
    if FRUIT_CLASSES_PATH.exists():
        classes = [
            line.strip()
            for line in FRUIT_CLASSES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        classes = ["Fresh_Apple", "Rotten_Apple"]
    return model, classes


def _compute_sharpness(arr: np.ndarray) -> float:
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    return float((gx + gy) / 2.0)


def _is_not_real_apple(arr: np.ndarray) -> bool:
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    max_rgb = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    chroma = max_rgb - min_rgb

    # وێنەی زۆر بێ-ڕەنگ (سپی/خۆڵەمێشی/ڕەش) یان ڕەنگی نا-سروشتیی سێوی ڕاستەقینە
    low_chroma_ratio = float(np.mean(chroma < 22.0))
    apple_color_mask = (
        ((r > 130) & (r > g + 25) & (r > b + 25))
        | ((g > 110) & (g > r + 10) & (g > b + 15))
        | ((r > 150) & (g > 110) & (b < 90))
        | ((r > 65) & (g > 35) & (b < 55) & (r > b + 15))
    )
    apple_color_ratio = float(np.mean(apple_color_mask))

    if low_chroma_ratio > 0.72 and apple_color_ratio < 0.18:
        return True
    if apple_color_ratio < 0.08:
        return True
    return False


weather_df, frost_model = load_frost_assets()
leaf_model, leaf_classes = load_leaf_model()
fruit_model, fruit_classes = load_fruit_model()

st.title("🍎 سیستەمی زیرەکی شەختە و سێوی چۆمان")
st.caption("پێشبینیی شەختەی کەشوهەوا، ناسینەوەی نەخۆشیی گەڵای سێو، و پشکنینی کوالێتیی بەری سێو.")

tab1, tab2, tab3 = st.tabs(
    [
        "❄️ شەختەی چۆمان",
        "🍃 نەخۆشیی گەڵای سێو",
        "🍎 پشکنینی بەری سێو",
    ]
)

with tab1:
    st.subheader("پێشبینیی شەختە بۆ باخەکانی چۆمان")
    if st.button("🔄 نوێکردنەوەی کەشوهەوا و ڕاهێنانەوەی مۆدێل", key="refresh_weather_btn"):
        try:
            fresh_df = _fetch_choman_weather()
            _atomic_write_text(WEATHER_CSV, fresh_df.to_csv(index=False))
            _train_and_save_frost_model(fresh_df)
            st.cache_resource.clear()
            weather_df, frost_model = load_frost_assets()
            st.success("کەشوهەوای چۆمان نوێ کرایەوە و مۆدێلی شەختە دووبارە ڕاهێنرا.")
        except Exception as exc:
            st.error(f"هەڵە لە نوێکردنەوەی کەشوهەوا: {exc}")

    c1, c2, c3, c4 = st.columns(4)
    latest = weather_df.iloc[-1]
    c1.metric("پلەی گەرمی (°C)", f"{float(latest['temp_c']):.1f}")
    c2.metric("شێ (%)", f"{float(latest['humidity']):.0f}%")
    c3.metric("خێرایی با (km/h)", f"{float(latest['wind_kmh']):.1f}")
    c4.metric("باران (mm)", f"{float(latest['precip_mm']):.1f}")

    frost_model, preds, probs = _predict_frost(frost_model, weather_df)

    latest_risk = int(preds[-1])
    latest_prob = float(probs[-1]) * 100.0
    if latest_risk == 1 or float(latest["temp_c"]) <= 1.0:
        st.error(f"⚠️ مەترسیی شەختە هەیە! ئەگەری شەختە: {latest_prob:.1f}%")
    else:
        st.success(f"✅ لە ئێستادا مەترسیی شەختەی کەمە — ئەگەری شەختە: {latest_prob:.1f}%")

    st.dataframe(weather_df.tail(24), use_container_width=True)

with tab2:
    st.subheader("پشکنین و ناسینەوەی نەخۆشیی گەڵای سێو")
    if leaf_model is None or not leaf_classes:
        st.error("❌ فایلی leaf_model.keras یان leaf_classes.txt نەدۆزرایەوە.")
    else:
        leaf_file = st.file_uploader(
            "وێنەی گەڵای سێو هەڵبژێرە",
            type=["jpg", "jpeg", "png", "webp"],
            key="leaf_uploader",
        )
        if leaf_file is not None:
            image = Image.open(leaf_file).convert("RGB")
            st.image(image, caption="وێنەی بارکراوی گەڵا", use_container_width=True)

            arr = np.asarray(image.resize(IMG_SIZE), dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

            plant_like_mask = (
                ((g > r + 8) & (g > b + 5))
                | ((r > 110) & (g > 90) & (b < 95))
                | ((r > 70) & (g > 45) & (b < 65) & (r > b + 20))
            )
            plant_ratio = float(np.mean(plant_like_mask))
            sharpness = _compute_sharpness(arr)

            if plant_ratio < 0.12:
                st.error("❌ ئەم وێنەیە گەڵای سێو نییە و هیچ پێکهاتە و ڕەنگێکی گەڵای ڕووەکی تێدا نابینرێت.")
            elif sharpness < 2.2:
                st.warning("🔍 وێنەکە زۆر تەڵ یان ناڕوونە؛ تکایە وێنەیەکی ڕوونتری گەڵای سێو دابنێ.")
            else:
                img_batch = np.expand_dims(arr, axis=0)
                preds = leaf_model.predict(img_batch, verbose=0)[0]
                best_idx = int(np.argmax(preds))
                best_label = leaf_classes[best_idx]
                confidence = float(preds[best_idx]) * 100.0

                if confidence < 80.0:
                    st.warning(f"⚠️ گومانی نەدڵنیایی هەیە ({confidence:.1f}%) — وێنەکە لە نزیکتر و ڕوونتر بگرە تا بڕیاری دروست بدات.")
                else:
                    st.success(f"ئەنجام: {best_label} — متمانە: {confidence:.1f}%")

                st.markdown("**ڕێژەی ئەگەر بۆ هەموو پۆلەکان:**")
                for label, score in zip(leaf_classes, preds):
                    st.write(f"- {label}: {float(score) * 100.0:.1f}%")

with tab3:
    st.subheader("پشکنینی دۆخ و کوالێتیی بەری سێو")
    st.caption("وێنەی بەری سێو بار بکە بۆ زانینی ئەوەی ساغە (Fresh_Apple) یان خراپبووە (Rotten_Apple).")

    if fruit_model is None:
        st.error("❌ فایلی fruit_model.keras نەدۆزرایەوە؛ سەرەتا python train_fruit.py ڕەن بکە.")
    else:
        fruit_file = st.file_uploader(
            "وێنەی سێو هەڵبژێرە",
            type=["jpg", "jpeg", "png", "webp"],
            key="fruit_uploader",
        )

        if fruit_file is not None:
            f_img = Image.open(fruit_file).convert("RGB")
            st.image(f_img, caption="وێنەی بارکراوی بەری سێو", use_container_width=True)

            f_arr = np.asarray(f_img.resize(IMG_SIZE), dtype=np.float32)
            sharpness = _compute_sharpness(f_arr)

            if _is_not_real_apple(f_arr):
                st.error("❌ ئەمە سێوی ڕاستەقینە نییە؛ تکایە وێنەی بەری سێوی ڕاستەقینە بار بکە.")
            elif sharpness < 1.8:
                st.warning("🔍 وێنەکە زۆر تەڵ یان ناڕوونە؛ وێنەیەکی ڕوونتری سێو دابنێ.")
            else:
                f_batch = np.expand_dims(f_arr, axis=0)
                f_preds = fruit_model.predict(f_batch, verbose=0)[0]
                best_idx = int(np.argmax(f_preds))
                best_label = fruit_classes[best_idx]
                confidence = float(f_preds[best_idx]) * 100.0

                if confidence < 75.0:
                    st.warning(f"⚠️ گومانی نەدڵنیایی هەیە ({confidence:.1f}%) — وێنەکە ڕوونتر یان لە گۆشەیەکی دیارتر بگرە.")
                else:
                    st.success(f"ئەنجام: {best_label} — متمانە: {confidence:.1f}%")

                st.markdown("**ڕێژەی ئەگەر بۆ هەر پۆلێک:**")
                for label, score in zip(fruit_classes, f_preds):
                    st.write(f"- {label}: {float(score) * 100.0:.1f}%")