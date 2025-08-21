import pandas as pd


def choose_time_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"No valid time column found among: {candidates}")


def to_datetime_tz(df: pd.DataFrame, col: str, tz: str) -> pd.Series:
    s = pd.to_datetime(df[col], errors="coerce")
    if s.dt.tz is None:
        s = s.dt.tz_localize(tz)
    return s
