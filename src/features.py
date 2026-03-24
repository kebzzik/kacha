import pandas as pd


def add_lag_features(df: pd.DataFrame, lags_hours: list[int]) -> pd.DataFrame:
    """Лаги только по своему мосту (groupby bridge_id) — мосты между собой не связаны."""
    df = df.copy()
    for h in lags_hours:
        df[f"lag_{h}h"] = df.groupby("bridge_id")["water_level"].shift(h)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Скользящие статистики только по своему мосту — без кросс-мостовой утечки."""
    df = df.copy()
    group = df.groupby("bridge_id")["water_level"]
    for w in (3, 6, 12, 24):
        df[f"roll_mean_{w}h"] = group.transform(lambda s, w=w: s.rolling(w).mean())
    df["roll_std_24h"] = group.transform(lambda s: s.rolling(24).std())
    df["roll_max_24h"] = group.transform(lambda s: s.rolling(24).max())
    df["roll_min_24h"] = group.transform(lambda s: s.rolling(24).min())
    return df


def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Тренды (diff) только по своему мосту."""
    df = df.copy()
    group = df.groupby("bridge_id")["water_level"]
    df["diff_1h"] = group.diff(1)
    df["diff_2h"] = group.diff(2)
    df["diff_3h"] = group.diff(3)
    df["diff_6h"] = group.diff(6)
    df["diff_12h"] = group.diff(12)
    df["diff_24h"] = group.diff(24)
    df["accel_1h"] = group.diff(1).diff(1)
    df["recent_slope_6h"] = df["diff_6h"] / 6.0
    df["recent_slope_12h"] = df["diff_12h"] / 12.0
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" not in df.columns:
            raise ValueError("Ожидается либо DatetimeIndex, либо колонка 'timestamp'")
        df = df.set_index("timestamp")

    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["day_of_year"] = df.index.dayofyear
    df = df.reset_index()
    return df


def add_target(df: pd.DataFrame, horizon_hours: int = 24) -> pd.DataFrame:
    """Целевая переменная — уровень того же моста через horizon_hours (без кросс-моста)."""
    df = df.copy()
    df["target"] = (
        df.groupby("bridge_id")["water_level"].shift(-horizon_hours)
    )
    return df


def build_feature_matrix(
    df: pd.DataFrame,
    horizon_hours: int = 24,
    lags_hours: list[int] | None = None,
) -> pd.DataFrame:
    """Лаги, rolling, тренды, календарь, target (water_level через horizon_hours)."""
    if lags_hours is None:
        lags_hours = [1, 3, 6, 12, 24, 48]

    df_feat = df.copy()
    df_feat = add_lag_features(df_feat, lags_hours)
    df_feat = add_rolling_features(df_feat)
    df_feat = add_trend_features(df_feat)
    df_feat = add_calendar_features(df_feat)
    df_feat = add_target(df_feat, horizon_hours=horizon_hours)

    df_feat = df_feat.dropna().reset_index(drop=True)
    return df_feat

