from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from data_loader import load_raw_data
from features import build_feature_matrix
from preprocessing import clean_data, resample_hourly
from train import RAW_PATH, MODEL_PATH, PROJECT_ROOT, WEATHER_PATH, GISMETEO_HTML
from weather import load_or_fetch_weather, merge_weather_into_sensor_df


def run_inference(
    horizon_hours: int = 24,
    output_path: Path | None = None,
) -> Path:
    if output_path is None:
        output_path = PROJECT_ROOT / "outputs" / f"prediction_H{horizon_hours}.csv"

    df_raw = load_raw_data(RAW_PATH)
    df_clean = clean_data(df_raw)
    df_resampled = resample_hourly(df_clean, freq="1h")
    print("Загрузка погоды (weather.py)...")
    try:
        ts_min, ts_max = df_resampled["timestamp"].min(), df_resampled["timestamp"].max()
        df_weather = load_or_fetch_weather(ts_min, ts_max, gismeteo_html_path=GISMETEO_HTML if GISMETEO_HTML.exists() else None, out_path=WEATHER_PATH)
        if not df_weather.empty:
            df_resampled = merge_weather_into_sensor_df(df_resampled, df_weather)
            print("Погода добавлена в данные для предсказания.")
    except Exception as e:
        print(f"Погода не загружена ({e}), предсказание только по сенсорам.")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена по пути {MODEL_PATH}. Сначала запустите train.py."
        )

    bundle = joblib.load(MODEL_PATH)
    if horizon_hours not in bundle:
        raise KeyError(
            f"В файле моделей нет горизонта H={horizon_hours}. "
            f"Доступные горизонты: {sorted(bundle.keys())}"
        )
    horizon_bundle = bundle[horizon_hours]
    model = horizon_bundle["model"]
    model_type = horizon_bundle.get("model_type", "ridge")
    feature_cols = horizon_bundle["feature_cols"]
    lags_hours = horizon_bundle.get("lags_hours")
    lag_col = horizon_bundle.get("baseline_lag_col")

    df_feat = build_feature_matrix(
        df_resampled,
        horizon_hours=horizon_hours,
        lags_hours=lags_hours,
    )
    print(f"Строк для инференса (после фичей, H={horizon_hours}): {len(df_feat)}")

    df_feat = df_feat.sort_values("timestamp")
    split_idx = int(len(df_feat) * 0.8)
    df_inf = df_feat.iloc[split_idx:].copy()

    X_inf = df_inf[feature_cols]

    if model_type == "residual_lgbm" and lag_col in df_inf.columns:
        base = df_inf[lag_col].to_numpy(dtype=float)
        resid_pred = model.predict(X_inf)
        k = horizon_bundle.get("bias_rate_per_hour")
        bias = (k * horizon_hours) if k is not None else horizon_bundle.get("val_bias_correction", 0.0)
        preds = base + resid_pred + bias
    else:
        preds = model.predict(X_inf)

    risk_class_col = None
    if "risk_model" in horizon_bundle and "risk_labels" in horizon_bundle:
        risk_pred = horizon_bundle["risk_model"].predict(X_inf)
        risk_labels = horizon_bundle["risk_labels"]
        risk_class_col = [risk_labels[i] for i in risk_pred]

    out_dict = {
        "timestamp": df_inf["timestamp"].values,
        "bridge_id": df_inf["bridge_id"].values,
        f"actual_water_level_t_plus_{horizon_hours}h": df_inf["target"].values,
        f"prediction_water_level_t_plus_{horizon_hours}h": preds,
    }
    if risk_class_col is not None:
        out_dict["risk_class"] = risk_class_col
    submission = pd.DataFrame(out_dict)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False, encoding="utf-8-sig", sep=";")
    print(f"Файл с предсказаниями сохранён в {output_path}")
    return output_path


def get_validation_chart_data(horizon_hours: int):
    df_raw = load_raw_data(RAW_PATH)
    df_clean = clean_data(df_raw)
    df_resampled = resample_hourly(df_clean, freq="1h")
    try:
        ts_min, ts_max = df_resampled["timestamp"].min(), df_resampled["timestamp"].max()
        df_weather = load_or_fetch_weather(
            ts_min, ts_max,
            gismeteo_html_path=GISMETEO_HTML if GISMETEO_HTML.exists() else None,
            out_path=WEATHER_PATH,
        )
        if not df_weather.empty:
            df_resampled = merge_weather_into_sensor_df(df_resampled, df_weather)
    except Exception:
        pass

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}. Запустите train.py.")
    bundle = joblib.load(MODEL_PATH)
    if horizon_hours not in bundle:
        raise KeyError(f"Горизонт H={horizon_hours} не найден в модели. Доступны: {sorted(bundle.keys())}")

    horizon_bundle = bundle[horizon_hours]
    model = horizon_bundle["model"]
    model_type = horizon_bundle.get("model_type", "ridge")
    feature_cols = horizon_bundle["feature_cols"]
    lags_hours = horizon_bundle.get("lags_hours")
    lag_col = horizon_bundle.get("baseline_lag_col")

    df_feat = build_feature_matrix(
        df_resampled,
        horizon_hours=horizon_hours,
        lags_hours=lags_hours,
    )
    df_feat = df_feat.sort_values("timestamp")
    split_idx = int(len(df_feat) * 0.8)
    val_df = df_feat.iloc[split_idx:].copy()

    val_with_target = val_df.dropna(subset=["target"])
    if val_with_target.empty:
        val_with_target = val_df.copy()

    X_val = val_with_target[feature_cols]
    if model_type == "residual_lgbm" and lag_col in val_with_target.columns:
        base = val_with_target[lag_col].to_numpy(dtype=float)
        resid_pred = model.predict(X_val)
        k = horizon_bundle.get("bias_rate_per_hour")
        bias = (k * horizon_hours) if k is not None else horizon_bundle.get("val_bias_correction", 0.0)
        preds = base + resid_pred + bias
    else:
        preds = model.predict(X_val)

    val_with_target = val_with_target.copy()
    val_with_target["_pred"] = preds

    agg = val_with_target.groupby("timestamp", as_index=False).agg({"target": "mean", "_pred": "mean"})
    timestamps = pd.to_datetime(agg["timestamp"].values) + pd.Timedelta(hours=horizon_hours)
    labels = [str(ts) for ts in timestamps]
    actual_raw = agg["target"].tolist()
    prediction_raw = agg["_pred"].astype(float).tolist()
    actual = [None if pd.isna(x) else float(abs(x)) for x in actual_raw]
    prediction = [None if pd.isna(x) else float(abs(x)) for x in prediction_raw]
    n = min(horizon_hours, len(labels))
    return labels[-n:], actual[-n:], prediction[-n:]


if __name__ == "__main__":
    import sys
    horizons = [6, 24, 72]
    if len(sys.argv) > 1:
        try:
            horizons = [int(sys.argv[1])]
        except ValueError:
            pass
    for h in horizons:
        try:
            run_inference(horizon_hours=h)
        except KeyError:
            print(f"Горизонт H={h} пропущен (нет в модели).")

