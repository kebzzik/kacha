import pandas as pd
from pathlib import Path


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Загрузка исходного CSV (multipart: skiprows=4). Колонки sensor_id→bridge_id, value→water_level, ts_create→timestamp."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    df = pd.read_csv(
        path,
        sep=";",
        skiprows=4,
    )

    rename_map = {
        "sensor_id": "bridge_id",
        "value": "water_level",
        "ts_create": "timestamp",
    }
    existing = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=existing)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")

    keep_cols = [c for c in ["bridge_id", "timestamp", "water_level"] if c in df.columns]
    df = df[keep_cols].copy()

    return df


def save_processed(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
