import os
import tempfile
from datetime import date, timedelta
import pandas as pd
import requests

from train_model import CSV_PATH, train_and_save

LATITUDE = 36.636
LONGITUDE = 44.864
TIMEZONE = "Asia/Baghdad"

REQUIRED_COLS = [
    "time",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "date",
    "relative_humidity_2m",
    "surface_pressure",
]


def _atomic_write_csv(df: pd.DataFrame, csv_path: str) -> None:
    target_dir = os.path.dirname(os.path.abspath(csv_path))
    fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            df.to_csv(f, index=False)
        os.replace(tmp_path, csv_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _clean_weather_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "date" not in df.columns and "time" in df.columns:
        df["date"] = df["time"]
    if "time" not in df.columns and "date" in df.columns:
        df["time"] = df["date"]

    for col in REQUIRED_COLS:
        if col not in df.columns:
            df[col] = pd.NA

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    df["time"] = df["date"]

    numeric_cols = [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max",
        "relative_humidity_2m",
        "surface_pressure",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["temperature_2m_max", "temperature_2m_min"], how="all")
    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").reset_index(drop=True)
    return df[REQUIRED_COLS]


def fetch_new_weather(start_date_str: str, end_date_str: str) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date_str,
        "end_date": end_date_str,
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "wind_speed_10m_max",
        ],
        "hourly": [
            "relative_humidity_2m",
            "surface_pressure",
        ],
        "timezone": TIMEZONE,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    daily_raw = payload.get("daily", {})
    daily_df = pd.DataFrame({
        "time": daily_raw.get("time", []),
        "date": daily_raw.get("time", []),
        "temperature_2m_max": daily_raw.get("temperature_2m_max", []),
        "temperature_2m_min": daily_raw.get("temperature_2m_min", []),
        "precipitation_sum": daily_raw.get("precipitation_sum", []),
        "wind_speed_10m_max": daily_raw.get("wind_speed_10m_max", []),
    })
    if daily_df.empty:
        return pd.DataFrame(columns=REQUIRED_COLS)

    hourly_raw = payload.get("hourly", {})
    if hourly_raw.get("time"):
        hourly_df = pd.DataFrame({
            "dt": pd.to_datetime(hourly_raw["time"], errors="coerce"),
            "relative_humidity_2m": pd.to_numeric(hourly_raw.get("relative_humidity_2m"), errors="coerce"),
            "surface_pressure": pd.to_numeric(hourly_raw.get("surface_pressure"), errors="coerce"),
        }).dropna(subset=["dt"])
        hourly_df["date"] = hourly_df["dt"].dt.strftime("%Y-%m-%d")
        hourly_daily = hourly_df.groupby("date", as_index=False)[
            ["relative_humidity_2m", "surface_pressure"]
        ].mean()
        merged = daily_df.merge(hourly_daily, on="date", how="left")
    else:
        merged = daily_df
        merged["relative_humidity_2m"] = pd.NA
        merged["surface_pressure"] = pd.NA

    return _clean_weather_df(merged)


def update_dataset_and_model(csv_path: str = CSV_PATH) -> dict:
    if os.path.exists(csv_path):
        old_df = _clean_weather_df(pd.read_csv(csv_path, encoding="utf-8-sig"))
    else:
        old_df = pd.DataFrame(columns=REQUIRED_COLS)

    old_count = len(old_df)
    last_date_str = old_df["date"].iloc[-1] if old_count > 0 else "2018-01-01"
    start_dt = date.fromisoformat(last_date_str) + timedelta(days=1)
    end_dt = date.today() - timedelta(days=1)

    if start_dt > end_dt:
        return {
            "added_rows": 0,
            "total_rows": old_count,
            "last_date": last_date_str,
            "retrained": False,
        }

    new_df = fetch_new_weather(start_dt.isoformat(), end_dt.isoformat())
    combined = _clean_weather_df(pd.concat([old_df, new_df], ignore_index=True))
    added_rows = len(combined) - old_count

    _atomic_write_csv(combined, csv_path)

    retrained = False
    if added_rows > 0:
        train_and_save(csv_path=csv_path)
        retrained = True

    return {
        "added_rows": added_rows,
        "total_rows": len(combined),
        "last_date": combined["date"].iloc[-1] if len(combined) > 0 else last_date_str,
        "retrained": retrained,
    }


if __name__ == "__main__":
    result = update_dataset_and_model()
    print(
        f"کۆتایی هات | ڕیزی نوێ زیادکراو: {result['added_rows']} | "
        f"کۆی ڕیزەکان: {result['total_rows']} | دوایین بەروار: {result['last_date']} | "
        f"مۆدێل نوێکرایەوە: {result['retrained']}"
    )