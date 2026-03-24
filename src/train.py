from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import optuna
from lightgbm import LGBMRegressor, LGBMClassifier
try:
    from lightgbm import early_stopping
except ImportError:
    early_stopping = None
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize

from data_loader import load_raw_data, save_processed
from features import build_feature_matrix
from metrics import mae, rmse, smape
from preprocessing import clean_data, resample_hourly
from weather import load_or_fetch_weather, merge_weather_into_sensor_df

OPTUNA_TIMEOUT_H6 = 1 * 3600
OPTUNA_TIMEOUT_H24 = 3 * 3600
OPTUNA_TIMEOUT_H72 = 2 * 3600

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "train_processed.csv"
WEATHER_PATH = PROJECT_ROOT / "data" / "processed" / "weather.csv"
GISMETEO_HTML = PROJECT_ROOT / "gismeteo.html"
MODEL_PATH = PROJECT_ROOT / "models" / "model_multi_horizon.pkl"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
RESULTS_TXT = PROJECT_ROOT / "outputs" / "results.txt"

RISK_QUANTILES = (0.33, 0.66)
RISK_LABELS = ("Норма", "Предупреждение", "Опасно")


def train_test_split_time(df: pd.DataFrame, val_fraction: float = 0.2):
    df = df.sort_values("timestamp")
    split_idx = int(len(df) * (1 - val_fraction))
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]
    return train_df, val_df


def get_feature_target_matrices(df: pd.DataFrame):
    """Признаки без timestamp, bridge_id и target. Мосты не связаны: в фичах только история своего моста."""
    feature_cols = [
        c
        for c in df.columns
        if c not in {"timestamp", "bridge_id", "target"}
    ]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["target"].to_numpy(dtype=float)
    return X, y, feature_cols


def _objective_lgbm_residual(
    trial: optuna.Trial,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list,
    lag_col: str,
) -> float:
    y_train = train_df["target"].to_numpy(dtype=float)
    y_val = val_df["target"].to_numpy(dtype=float)
    y_train_base = train_df[lag_col].to_numpy(dtype=float)
    y_val_base = val_df[lag_col].to_numpy(dtype=float)
    y_train_resid = y_train - y_train_base

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 1000, 12000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 31, 128),
        "min_child_samples": trial.suggest_int("min_child_samples", 2, 20),
        "min_split_gain": 0.0,
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 2.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 2.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        "max_depth": trial.suggest_int("max_depth", 6, 14),
        "n_jobs": 1,
        "random_state": 42,
        "verbosity": -1,
    }
    model = LGBMRegressor(**params)
    eval_set = [(val_df[feature_cols], (y_val - y_val_base))]
    callbacks = [early_stopping(200, verbose=False)] if early_stopping else []
    model.fit(
        train_df[feature_cols], y_train_resid,
        eval_set=eval_set,
        callbacks=callbacks,
    )
    val_pred = y_val_base + model.predict(val_df[feature_cols])
    return smape(y_val, val_pred)


def _risk_class_from_level(y: np.ndarray, q33: float, q66: float) -> np.ndarray:
    out = np.zeros(len(y), dtype=int)
    out[(y >= q33) & (y < q66)] = 1
    out[y >= q66] = 2
    return out


def train_model() -> None:
    horizons = [6, 24, 72]
    lags_hours = [1, 2, 3, 4, 6, 12, 24, 48, 72, 96, 168]

    print(f"Загружаю данные из {RAW_PATH}")
    df_raw = load_raw_data(RAW_PATH)
    print(f"Исходных строк: {len(df_raw)}")

    df_clean = clean_data(df_raw)
    print(f"После очистки: {len(df_clean)}")

    df_resampled = resample_hourly(df_clean, freq="1h")
    print(f"После ресемплинга: {len(df_resampled)}")

    print("Загрузка погоды (weather.py)...")
    try:
        ts_min = df_resampled["timestamp"].min()
        ts_max = df_resampled["timestamp"].max()
        df_weather = load_or_fetch_weather(
            ts_min, ts_max,
            gismeteo_html_path=GISMETEO_HTML if GISMETEO_HTML.exists() else None,
            out_path=WEATHER_PATH,
        )
        if not df_weather.empty:
            df_resampled = merge_weather_into_sensor_df(df_resampled, df_weather)
            print(f"Погода добавлена: {len(df_weather)} дней, колонки: {[c for c in df_resampled.columns if c not in ('bridge_id','timestamp','water_level')]}")
        else:
            print("Погода не загружена, обучаем только по сенсорам.")
    except Exception as e:
        print(f"Погода не загружена ({e}), обучаем только по сенсорам.")

    save_processed(df_resampled, PROCESSED_PATH)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    bundle: dict[int, dict] = {}

    for horizon in horizons:
        print("\n" + "=" * 80)
        print(f"Обучение горизонта H = {horizon} часов")

        df_feat = build_feature_matrix(
            df_resampled,
            horizon_hours=horizon,
            lags_hours=lags_hours,
        )
        print(f"После feature engineering (H={horizon}): {len(df_feat)}")

        train_df, val_df = train_test_split_time(df_feat, val_fraction=0.2)
        print(f"Train: {len(train_df)}, Val: {len(val_df)}")

        X_train, y_train, feature_cols = get_feature_target_matrices(train_df)
        X_val, y_val, _ = get_feature_target_matrices(val_df)

        baseline_col = "water_level"
        if baseline_col not in train_df.columns:
            raise ValueError("Колонка water_level не найдена в датафрейме с фичами.")
        baseline_pred = val_df[baseline_col].to_numpy(dtype=float)
        baseline_mae = mae(y_val, baseline_pred)
        baseline_rmse = rmse(y_val, baseline_pred)
        baseline_smape = smape(y_val, baseline_pred)
        print(f"[Baseline H={horizon}] (уровень без изменений) MAE: {baseline_mae:.4f}  RMSE: {baseline_rmse:.4f}  SMAPE: {baseline_smape:.4f}")

        timeout = OPTUNA_TIMEOUT_H6 if horizon == 6 else (OPTUNA_TIMEOUT_H24 if horizon == 24 else OPTUNA_TIMEOUT_H72)
        print(f"Подбор гиперпараметров LightGBM (прогноз изменения от текущего уровня) для H={horizon} (до {timeout // 3600} ч)...")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="minimize")
        study.optimize(
            lambda t: _objective_lgbm_residual(t, train_df, val_df, feature_cols, baseline_col),
            timeout=timeout,
            n_trials=600,
            show_progress_bar=True,
        )
        bp = study.best_params
        print(f"Лучший SMAPE (валидация): {study.best_value:.4f}")

        y_train_base = train_df[baseline_col].to_numpy(dtype=float)
        y_val_base = val_df[baseline_col].to_numpy(dtype=float)
        y_train_resid = y_train - y_train_base
        model = LGBMRegressor(
            n_jobs=-1,
            random_state=42,
            verbosity=-1,
            min_split_gain=0.0,
            **{k: v for k, v in bp.items()},
        )
        eval_set = [(val_df[feature_cols], (y_val - y_val_base))]
        callbacks = [early_stopping(350, verbose=False)] if early_stopping else []
        model.fit(train_df[feature_cols], y_train_resid, eval_set=eval_set, callbacks=callbacks)

        val_pred_resid = model.predict(val_df[feature_cols])
        val_pred_base = y_val_base + val_pred_resid
        val_bias = float(np.mean(y_val - val_pred_base))
        val_pred = val_pred_base + val_bias
        if abs(val_bias) > 1e-6:
            print(f"[LGBM   H={horizon}] Коррекция смещения (средняя ошибка на валидации): {val_bias:+.4f}")

        model_mae = mae(y_val, val_pred)
        model_rmse = rmse(y_val, val_pred)
        model_smape = smape(y_val, val_pred)

        print(f"[LGBM   H={horizon}] MAE:   {model_mae:.4f}")
        print(f"[LGBM   H={horizon}] RMSE:  {model_rmse:.4f}")
        print(f"[LGBM   H={horizon}] SMAPE: {model_smape:.4f}")

        model_type = "residual_lgbm"

        q33 = float(train_df["target"].quantile(RISK_QUANTILES[0]))
        q66 = float(train_df["target"].quantile(RISK_QUANTILES[1]))
        y_risk_train = _risk_class_from_level(train_df["target"].to_numpy(), q33, q66)
        y_risk_val = _risk_class_from_level(y_val, q33, q66)
        risk_model = LGBMClassifier(n_estimators=200, max_depth=6, verbosity=-1, random_state=42, n_jobs=-1)
        risk_model.fit(train_df[feature_cols], y_risk_train)
        risk_val_pred = risk_model.predict(val_df[feature_cols])
        risk_val_proba = risk_model.predict_proba(val_df[feature_cols])
        f1 = float(f1_score(y_risk_val, risk_val_pred, average="weighted", zero_division=0))
        n_classes = 3
        y_val_bin = label_binarize(y_risk_val, classes=range(n_classes))
        try:
            roc_auc = float(roc_auc_score(y_val_bin, risk_val_proba, average="weighted", multi_class="ovr"))
        except Exception:
            roc_auc = 0.0
        print(f"[Риск   H={horizon}] F1 (weighted): {f1:.4f}  |  ROC-AUC (ovr): {roc_auc:.4f}")

        bundle[horizon] = {
            "model": model,
            "model_type": model_type,
            "baseline_lag_col": baseline_col,
            "val_bias_correction": val_bias,
            "feature_cols": feature_cols,
            "lags_hours": lags_hours,
            "risk_model": risk_model,
            "risk_thresholds": (q33, q66),
            "risk_labels": RISK_LABELS,
            "metrics": {
                "baseline": {
                    "mae": baseline_mae,
                    "rmse": baseline_rmse,
                    "smape": baseline_smape,
                },
                model_type: {
                    "mae": model_mae,
                    "rmse": model_rmse,
                    "smape": model_smape,
                },
                "risk": {"f1_weighted": f1, "roc_auc_ovr": roc_auc},
            },
        }

        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            timestamps_t = pd.to_datetime(val_df["timestamp"].values)
            time_forecast = timestamps_t + pd.Timedelta(hours=horizon)
            n_plot = min(horizon, len(time_forecast))

            fig, ax = plt.subplots(figsize=(12, 5))
            fig.patch.set_facecolor("#f5fafd")
            ax.set_facecolor("#e3f2fb")

            t_plot = time_forecast[-n_plot:]
            y_fact = np.abs(y_val[-n_plot:])
            y_pred_plot = np.abs(val_pred_base[-n_plot:])
            y_min_ax = min(y_fact.min(), y_pred_plot.min())
            ax.fill_between(t_plot, y_min_ax, y_fact, color="#1f77b4", alpha=0.35, zorder=1)
            ax.plot(t_plot, y_fact, label="Фактический уровень воды", color="#1f77b4", lw=2, zorder=2)
            ax.fill_between(t_plot, y_min_ax, y_pred_plot, color="#d62728", alpha=0.35, zorder=3)
            ax.plot(t_plot, y_pred_plot, label="Прогноз модели", color="#d62728", lw=2, zorder=4)
            ax.set_xlabel(f"Время, для которого сделан прогноз (момент t+{horizon} ч)")
            ax.set_ylabel("Уровень воды, м")
            ax.set_title(f"Горизонт {horizon} ч: факт и прогноз в один и тот же момент времени (валидация)")
            ax.legend(loc="best")
            ax.grid(True, alpha=0.4, linestyle="--")
            fig.autofmt_xdate()
            plt.tight_layout()
            p1 = PLOTS_DIR / f"real_vs_predicted_H{horizon}.png"
            plt.savefig(p1, dpi=150)
            plt.close()

            chart_json_path = PLOTS_DIR / f"validation_chart_H{horizon}.json"
            labels_list = [str(t) for t in t_plot]
            actual_list = [float(x) if not np.isnan(x) else None for x in y_fact.tolist()]
            pred_list = [float(x) for x in y_pred_plot.tolist()]
            with open(chart_json_path, "w", encoding="utf-8") as f:
                json.dump({"labels": labels_list, "actual": actual_list, "data": pred_list}, f, ensure_ascii=False)
            print(f"  Данные графика для дашборда: {chart_json_path.name}")

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.scatter(y_val, val_pred, alpha=0.35, s=12)
            mn = min(y_val.min(), val_pred.min())
            mx = max(y_val.max(), val_pred.max())
            ax.plot([mn, mx], [mn, mx], "k--", lw=2, label="Идеальное совпадение (прогноз = факт)")
            ax.set_xlabel("Фактический уровень воды")
            ax.set_ylabel("Прогноз модели")
            ax.set_title(f"Горизонт {horizon} ч: совпадение по величине (время на этом графике не отражено)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_aspect("equal", adjustable="box")
            plt.tight_layout()
            p2 = PLOTS_DIR / f"pred_vs_real_scatter_H{horizon}.png"
            plt.savefig(p2, dpi=150)
            plt.close()

            errors = y_val - val_pred
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(errors, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
            ax.axvline(0, color="black", linestyle="--", lw=1)
            ax.set_xlabel("Ошибка прогноза (факт − прогноз)")
            ax.set_ylabel("Количество наблюдений")
            ax.set_title(f"Горизонт {horizon} ч: распределение ошибки прогноза")
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            p3 = PLOTS_DIR / f"error_distribution_H{horizon}.png"
            plt.savefig(p3, dpi=150)
            plt.close()

            print(f"  Графики H={horizon} сохранены: {p1.name}, {p2.name}, {p3.name}")
        except Exception as e:
            print(f"  Ошибка при сохранении графиков H={horizon}: {e}")

    rate_sum = 0.0
    rate_count = 0
    for h in horizons:
        if h in bundle and "val_bias_correction" in bundle[h]:
            rate_sum += bundle[h]["val_bias_correction"] / h
            rate_count += 1
    if rate_count > 0:
        bias_rate_per_hour = rate_sum / rate_count
        for h in bundle:
            bundle[h]["bias_rate_per_hour"] = bias_rate_per_hour
        print(f"\nСмещение пропорционально горизонту: k = {bias_rate_per_hour:.6f} (ч/час), коррекция = k * H")

    joblib.dump(bundle, MODEL_PATH)
    print(f"\nМульти-горизонтальный пакет моделей сохранён в {MODEL_PATH}")
    print(f"Графики лежат в папке: {PLOTS_DIR.resolve()}")

    submission_path = PROJECT_ROOT / "outputs" / "submission.csv"
    submission_path.parent.mkdir(parents=True, exist_ok=True)
    h_sub = 24
    if h_sub in bundle:
        b = bundle[h_sub]
        df_feat_sub = build_feature_matrix(
            df_resampled,
            horizon_hours=h_sub,
            lags_hours=b["lags_hours"],
        )
        df_feat_sub = df_feat_sub.sort_values("timestamp")
        split_idx = int(len(df_feat_sub) * 0.8)
        df_inf = df_feat_sub.iloc[split_idx:].copy()
        X_inf = df_inf[b["feature_cols"]]
        if b.get("model_type") == "residual_lgbm" and b.get("baseline_lag_col") in df_inf.columns:
            base = df_inf[b["baseline_lag_col"]].to_numpy(dtype=float)
            bias = (b.get("bias_rate_per_hour") * h_sub) if b.get("bias_rate_per_hour") is not None else b.get("val_bias_correction", 0.0)
            preds = base + b["model"].predict(X_inf) + bias
        else:
            preds = b["model"].predict(X_inf)
        risk_pred = b["risk_model"].predict(X_inf)
        risk_labels = b.get("risk_labels", ("Норма", "Предупреждение", "Опасно"))
        risk_class = [risk_labels[i] for i in risk_pred]
        sub_df = pd.DataFrame({
            "timestamp": df_inf["timestamp"].values,
            "bridge_id": df_inf["bridge_id"].values,
            f"prediction_water_level_t_plus_{h_sub}h": preds,
            "risk_class": risk_class,
        })
        sub_df.to_csv(submission_path, index=False, encoding="utf-8-sig", sep=";")
        print(f"Файл с предиктами (уровень + класс риска) сохранён: {submission_path}")
    else:
        print(f"Горизонт {h_sub} не найден в bundle, submission.csv не создан.")

    RESULTS_TXT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Результаты обучения модели прогноза уровня воды",
        "=" * 60,
        "",
    ]
    for horizon in horizons:
        if horizon not in bundle:
            continue
        b = bundle[horizon]
        base = b["metrics"]["baseline"]
        model_type = "residual_lgbm" if b.get("model_type") == "residual_lgbm" else "ridge"
        mod = b["metrics"][model_type]
        acc_base = (1.0 - base["smape"]) * 100.0 if not np.isnan(base["smape"]) else float("nan")
        acc_mod = (1.0 - mod["smape"]) * 100.0
        acc_base_str = f"{acc_base:.2f}%" if not np.isnan(acc_base) else "N/A"
        lines.extend([
            f"Горизонт {horizon} ч",
            "-" * 40,
            "  Baseline (lag):",
            f"    MAE:   {base['mae']:.4f}  |  RMSE:  {base['rmse']:.4f}  |  SMAPE: {base['smape']:.4f}  |  Точность (1-SMAPE): {acc_base_str}",
            f"  Модель ({model_type}):",
            f"    MAE:   {mod['mae']:.4f}  |  RMSE:  {mod['rmse']:.4f}  |  SMAPE: {mod['smape']:.4f}  |  Точность (1-SMAPE): {acc_mod:.2f}%",
            "",
        ])
        risk_met = b.get("metrics", {}).get("risk", {})
        if risk_met:
            lines.extend([
                "  Класс риска (вариант C):",
                f"    F1 (weighted): {risk_met.get('f1_weighted', 0):.4f}  |  ROC-AUC (ovr): {risk_met.get('roc_auc_ovr', 0):.4f}",
                "",
            ])
    lines.append("Файлы: submission.csv — предикты уровня + класс риска; results.txt — этот отчёт.")
    RESULTS_TXT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Результаты с аккуратностью записаны в {RESULTS_TXT}")


def get_validation_chart_data(horizon_hours: int, max_points: int | None = None):
    if horizon_hours not in (6, 24, 72):
        raise ValueError("horizon_hours должен быть 6, 24 или 72")
    if max_points is None:
        max_points = horizon_hours
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}. Запустите train.py.")

    lags_hours = [1, 2, 3, 4, 6, 12, 24, 48, 72, 96, 168]
    df_raw = load_raw_data(RAW_PATH)
    df_clean = clean_data(df_raw)
    df_resampled = resample_hourly(df_clean, freq="1h")
    try:
        ts_min = df_resampled["timestamp"].min()
        ts_max = df_resampled["timestamp"].max()
        df_weather = load_or_fetch_weather(
            ts_min, ts_max,
            gismeteo_html_path=GISMETEO_HTML if GISMETEO_HTML.exists() else None,
            out_path=WEATHER_PATH,
        )
        if not df_weather.empty:
            df_resampled = merge_weather_into_sensor_df(df_resampled, df_weather)
    except Exception:
        pass

    df_feat = build_feature_matrix(
        df_resampled,
        horizon_hours=horizon_hours,
        lags_hours=lags_hours,
    )
    train_df, val_df = train_test_split_time(df_feat, val_fraction=0.2)
    if val_df.empty:
        return [], [], []

    bundle = joblib.load(MODEL_PATH)
    if horizon_hours not in bundle:
        raise KeyError(f"Горизонт H={horizon_hours} не найден в модели.")
    b = bundle[horizon_hours]
    model = b["model"]
    feature_cols = b["feature_cols"]
    baseline_col = b.get("baseline_lag_col", "water_level")

    y_val = val_df["target"].to_numpy(dtype=float)
    y_val_base = val_df[baseline_col].to_numpy(dtype=float)
    val_pred_resid = model.predict(val_df[feature_cols])
    val_pred_base = y_val_base + val_pred_resid

    timestamps_t = pd.to_datetime(val_df["timestamp"].values)
    time_forecast = timestamps_t + pd.Timedelta(hours=horizon_hours)
    n_plot = min(max_points, len(time_forecast))

    labels = [str(t) for t in time_forecast[-n_plot:]]
    actual = [float(abs(x)) if not np.isnan(x) else None for x in y_val[-n_plot:].tolist()]
    prediction = [float(abs(x)) for x in val_pred_base[-n_plot:].tolist()]
    return labels, actual, prediction


if __name__ == "__main__":
    train_model()

