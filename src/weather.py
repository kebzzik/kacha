"""Метеоданные: Gismeteo (HTML) или Open-Meteo API, слияние с сенсорами по дате."""

from __future__ import annotations

import re
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import requests


KRASNOYARSK_LAT = 56.0153
KRASNOYARSK_LON = 92.8932

GISMETEO_MONTHS = {
    "Янв": 1, "Фев": 2, "Мар": 3, "Апр": 4, "Май": 5, "Июн": 6,
    "Июл": 7, "Авг": 8, "Сен": 9, "Окт": 10, "Ноя": 11, "Дек": 12,
}


def parse_gismeteo_archive_html(html_path: str | Path) -> pd.DataFrame | None:
    path = Path(html_path)
    if not path.exists():
        print("[weather] Gismeteo: файл не найден:", path)
        return None
    print("[weather] Gismeteo: парсинг архива по годам (страница архива Красноярска):", path.name)
    text = path.read_text(encoding="utf-8", errors="ignore")

    years = re.findall(r'<div class="year">(\d{4})</div>', text)
    if not years:
        print("[weather] Gismeteo: годы в архиве не найдены.")
        return None

    grid_spans = re.findall(r'grid-column:\s*(\d+)/(\d+)', text)
    month_counts = []
    for a, b in grid_spans[: len(years)]:
        month_counts.append(int(b) - int(a))
    if len(month_counts) != len(years):
        month_counts = [12] * (len(years) - 1) + [11]

    start = text.find('data-row="temperature-air"')
    if start == -1:
        print("[weather] Gismeteo: блок температуры архива не найден.")
        return None
    end = text.find('data-row="', start + 1)
    if end == -1:
        end = start + 200000
    block = text[start:end]
    all_values = re.findall(r'<temperature-value[^>]+value="([^"]+)"', block)
    if len(all_values) < 2:
        print("[weather] Gismeteo: в блоке температуры найдено недостаточно значений.")
        return None
    value_divs = [(all_values[i], all_values[i + 1]) for i in range(0, len(all_values), 2)]
    for i, (a, b) in enumerate(value_divs):
        try:
            fa, fb = float(a.replace(",", ".")), float(b.replace(",", "."))
            if fa < fb:
                value_divs[i] = (b, a)
        except ValueError:
            pass

    if len(value_divs) == 0:
        print("[weather] Gismeteo: значения температур в архиве не найдены.")
        return None

    rows = []
    idx = 0
    for yi, year in enumerate(years):
        y = int(year)
        n_months = month_counts[yi] if yi < len(month_counts) else 12
        for month in range(1, n_months + 1):
            if idx >= len(value_divs):
                break
            tmax_s, tmin_s = value_divs[idx]
            try:
                tmax = float(tmax_s.replace(",", "."))
                tmin = float(tmin_s.replace(",", "."))
            except ValueError:
                idx += 1
                continue
            date = datetime(y, month, 1).date()
            temp_avg = (tmax + tmin) / 2
            rows.append({
                "date": date,
                "temp_max": tmax,
                "temp_min": tmin,
                "temp_avg": temp_avg,
                "year_month": y * 100 + month,
            })
            idx += 1

    if not rows:
        print("[weather] Gismeteo: не удалось извлечь ни одной записи архива.")
        return None

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    print("[weather] Gismeteo: извлечён архив за", len(years), "лет,", len(df), "месяцев.")
    return df


def parse_gismeteo_html(html_path: str | Path) -> pd.DataFrame | None:
    path = Path(html_path)
    if not path.exists():
        print("[weather] Gismeteo: файл не найден:", path)
        return None
    print("[weather] Парсинг Gismeteo HTML:", path.name)
    text = path.read_text(encoding="utf-8", errors="ignore")

    df_archive = parse_gismeteo_archive_html(html_path)
    if df_archive is not None and len(df_archive) >= 10:
        return df_archive

    match = re.search(r"window\.M\.state\s*=\s*(\{.*?\});\s*window\.M\.state\.advert", text, re.DOTALL)
    if not match:
        match = re.search(r'"weather":\s*\{[^}]*"cw":\s*\{([^}]+)\}', text)
    if match:
        try:
            cw = re.search(r'"cw":\s*\{([^}]+)\}', text)
            if cw:
                block = cw.group(1)
                temp = re.search(r'"temperatureAir":\s*\[([^\]]+)\]', block)
                prec = re.search(r'"precipitation":\s*\[([^\]]+)\]', block)
                hum = re.search(r'"humidity":\s*\[([^\]]+)\]', block)
                press = re.search(r'"pressure":\s*\[([^\]]+)\]', block)
                date = re.search(r'"date":\s*\["([^"]+)"\]', block)
                if date and temp:
                    dt = date.group(1).replace("Z", "+00:00")[:10]
                    row = {
                        "date": pd.to_datetime(dt).date(),
                        "temp_avg": float(temp.group(1).strip()),
                        "precipitation": float(prec.group(1).strip()) if prec else 0,
                        "humidity": float(hum.group(1).strip()) if hum else None,
                        "pressure": float(press.group(1).strip()) if press else None,
                    }
                    print("[weather] Gismeteo: извлечена 1 запись (текущая погода), для архива используем Open-Meteo.")
                    return pd.DataFrame([row])
        except Exception as e:
            print("[weather] Gismeteo: ошибка парсинга cw:", e)
    print("[weather] Gismeteo: данных в HTML недостаточно, используем Open-Meteo.")
    return None


def fetch_open_meteo_historical(
    start_date: str,
    end_date: str,
    lat: float = KRASNOYARSK_LAT,
    lon: float = KRASNOYARSK_LON,
) -> pd.DataFrame:
    print("[weather] Open-Meteo: загрузка архива за", start_date, "—", end_date, "для Красноярска...")
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum"
        "&timezone=Asia/Krasnoyarsk"
    )
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print("[weather] Open-Meteo: ошибка запроса:", e)
        raise RuntimeError(f"Не удалось загрузить погоду Open-Meteo: {e}") from e

    daily = data.get("daily", {})
    if not daily or "time" not in daily:
        print("[weather] Open-Meteo: в ответе нет daily-данных.")
        return pd.DataFrame()

    df = pd.DataFrame({
        "date": pd.to_datetime(daily["time"]).date,
        "temp_max": daily.get("temperature_2m_max", [None] * len(daily["time"])),
        "temp_min": daily.get("temperature_2m_min", [None] * len(daily["time"])),
        "precipitation_sum": daily.get("precipitation_sum", [0] * len(daily["time"])),
        "snowfall_sum": daily.get("snowfall_sum", [0] * len(daily["time"])),
    })
    df["temp_avg"] = (df["temp_max"].astype(float) + df["temp_min"].astype(float)) / 2
    print("[weather] Open-Meteo: загружено", len(df), "дней погоды.")
    return df


def load_or_fetch_weather(
    date_min: pd.Timestamp | datetime,
    date_max: pd.Timestamp | datetime,
    gismeteo_html_path: str | Path | None = None,
    out_path: str | Path | None = None,
) -> pd.DataFrame:
    print("[weather] Модуль weather.py: запуск загрузки погоды.")
    d_min = pd.Timestamp(date_min).date()
    d_max = pd.Timestamp(date_max).date()
    print("[weather] Загрузка погоды за период:", d_min, "—", d_max)

    df_weather = None
    if gismeteo_html_path:
        df_weather = parse_gismeteo_html(gismeteo_html_path)

    if df_weather is None or df_weather.empty or len(df_weather) < 10:
        start = d_min.isoformat()
        end = d_max.isoformat()
        df_weather = fetch_open_meteo_historical(start, end)

    if df_weather.empty:
        print("[weather] Погода не получена, датасет пустой.")
        return pd.DataFrame()

    df_weather["date"] = pd.to_datetime(df_weather["date"])

    if "year_month" in df_weather.columns:
        df_weather = df_weather[
            (df_weather["date"].dt.date >= d_min) & (df_weather["date"].dt.date <= d_max)
        ].copy()
        if df_weather.empty:
            print("[weather] После фильтра по периоду записей не осталось, используем Open-Meteo.")
            df_weather = fetch_open_meteo_historical(d_min.isoformat(), d_max.isoformat())
            df_weather["date"] = pd.to_datetime(df_weather["date"])
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        df_weather.to_csv(out_path, index=False)
        print("[weather] Погода сохранена в:", out_path)
    return df_weather


def merge_weather_into_sensor_df(
    df: pd.DataFrame,
    df_weather: pd.DataFrame,
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    if df_weather.empty or timestamp_col not in df.columns:
        if df_weather.empty:
            print("[weather] Слияние: датасет погоды пустой, пропускаем.")
        elif timestamp_col not in df.columns:
            print("[weather] Слияние: в датафрейме нет колонки", timestamp_col)
        return df.copy()
    df = df.copy()
    df_weather = df_weather.copy()
    weather_cols = [c for c in df_weather.columns if c not in ("date", "_date", "year_month")]

    if "year_month" in df_weather.columns:
        df["_year_month"] = pd.to_datetime(df[timestamp_col]).dt.year * 100 + pd.to_datetime(df[timestamp_col]).dt.month
        merge_on = "_year_month"
        df = df.merge(
            df_weather[["year_month"] + weather_cols].rename(columns={"year_month": "_year_month"}),
            on="_year_month",
            how="left",
        )
        df = df.drop(columns=["_year_month"])
    else:
        df["_date"] = pd.to_datetime(df[timestamp_col]).dt.normalize().dt.date
        df_weather["_date"] = pd.to_datetime(df_weather["date"]).dt.date
        df = df.merge(
            df_weather[["_date"] + weather_cols],
            on="_date",
            how="left",
        )
        df = df.drop(columns=["_date"])
    print("[weather] Слияние: добавляем", len(weather_cols), "колонок погоды к сенсорам.")
    for c in weather_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0)
    return df
