import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Сортировка по мосту и времени, удаление дублей и выбросов по квантилям 0.01/0.99."""
    df = df.copy()

    df = df.sort_values(["bridge_id", "timestamp"])
    df = df.drop_duplicates()

    if "water_level" in df.columns:
        low = df["water_level"].quantile(0.01)
        high = df["water_level"].quantile(0.99)
        df = df[df["water_level"].between(low, high)]

    return df


def resample_hourly(df: pd.DataFrame, freq: str = "1h") -> pd.DataFrame:
    """Равномерный часовой ряд по каждому bridge_id. Пропуски заполняются только по прошлому (ffill), без использования будущих значений — иначе data leakage при прогнозе."""
    df = df.copy()

    if "timestamp" not in df.columns:
        raise ValueError("Ожидается колонка 'timestamp' для ресемплинга")

    if "bridge_id" not in df.columns:
        raise ValueError("Ожидается колонка 'bridge_id' для ресемплинга по мостам")

    df = df.set_index("timestamp")

    resampled_list: list[pd.DataFrame] = []
    for bridge_id, g in df.groupby("bridge_id"):
        g_res = g.resample(freq).mean(numeric_only=True)
        if "water_level" in g_res.columns:
            g_res["water_level"] = g_res["water_level"].ffill()
        g_res["bridge_id"] = bridge_id
        resampled_list.append(g_res)

    if not resampled_list:
        return pd.DataFrame(columns=["bridge_id", "timestamp", "water_level"])

    df_resampled = pd.concat(resampled_list)
    df_resampled = df_resampled.reset_index()

    cols = ["bridge_id", "timestamp"] + [
        c for c in df_resampled.columns if c not in ("bridge_id", "timestamp")
    ]
    df_resampled = df_resampled[cols]
    return df_resampled
