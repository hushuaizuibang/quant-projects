from pathlib import Path
import pandas as pd
import numpy as np
from config import FEATURES


def read_inputs(folder):
    def read(name):
        df = pd.read_csv(Path(folder) / (name + ".csv"), dtype={"symbol": str})
        for c in ("date", "exit_date"):
            if c in df:
                df[c] = pd.to_datetime(df[c], format="%Y-%m-%d")
        return df
    return read("daily"), read("ticks"), read("events") if (Path(folder)/"events.csv").exists() else None


def validate(daily, ticks, events):
    for df, fields in [(daily, FEATURES + ["open", "close"]),
                       (ticks, ["ms", "price", "volume"]),
                       (events, FEATURES + ["sealed", "premium"])]:
        if df is None:
            continue
        if df[["date", "symbol"]].isna().any().any() or not np.isfinite(df[fields]).all().all():
            raise ValueError("Missing key, invalid numeric value or incomplete input")
        if df is not ticks and df.duplicated(["date", "symbol"]).any():
            raise ValueError("Duplicate security-day")
    if (daily[["open", "close"]] <= 0).any().any() or (ticks[["price", "volume"]] <= 0).any().any():
        raise ValueError("Prices and volumes must be positive")
    if (ticks.ms < 0).any():
        raise ValueError("Negative time since continuous open")
    if events is not None and (not (events.exit_date > events.date).all()
                               or not events.sealed.isin([0, 1]).all()):
        raise ValueError("Invalid event label or exit date")
