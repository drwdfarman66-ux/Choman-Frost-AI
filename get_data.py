import pandas as pd
import requests

url = (
    "https://archive-api.open-meteo.com/v1/archive?"
    "latitude=36.62&longitude=44.88"
    "&start_date=2018-01-01&end_date=2025-12-31"
    "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"
    "&hourly=relative_humidity_2m,surface_pressure"
    "&timezone=auto"
)

response = requests.get(url)
data = response.json()

# داتای ڕۆژانە
daily_df = pd.DataFrame(data["daily"])
daily_df["time"] = pd.to_datetime(daily_df["time"])
daily_df["date"] = daily_df["time"].dt.date

# داتای کاتژمێری (شێ و پەستانی هەوا) و گۆڕینی بۆ تێکڕای ڕۆژانە
hourly_df = pd.DataFrame(data["hourly"])
hourly_df["time"] = pd.to_datetime(hourly_df["time"])
hourly_df["date"] = hourly_df["time"].dt.date

hourly_daily = hourly_df.groupby("date", as_index=False).agg({
    "relative_humidity_2m": "mean",
    "surface_pressure": "mean"
})

# تێکەڵکردنی هەردوو داتاکە
df = pd.merge(daily_df, hourly_daily, on="date")
df = df.dropna()

df.to_csv("choman_weather.csv", index=False)
print("داتای نوێ بە سەرکەوتوویی پاشەکەوت کرا. ژمارەی ڕیزەکان:", len(df))