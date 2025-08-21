from __future__ import annotations
import pandas as pd
import numpy as np
from .config import Config
from .utils.logging import get_logger

logger = get_logger("feat")


KEY_METRICS = [
    "EngineOilPressure", "EngineOilTemp",
    "HydrolicOilPress", "HydrolicOilTemp",
    "EngineRunhrs", "NoOfStrokes", "ConcreteVolume",
    "FuelLevel"
]


def resample_and_engineer(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Resample telemetry data and engineer rolling/delta features."""
    time_col = cfg.project["primary_time_cols"][0]
    if time_col not in df.columns:
        raise ValueError(f"Expected time col {time_col} in dataframe. Re-run loader.")

    # ensure datetime index
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.sort_values(time_col)
    id_cols = cfg.project.get("id_cols", [])
    keep_cols = [c for c in id_cols if c in df.columns]
    # set index for resampling
    df = df.set_index(time_col)

    rule = cfg["features"]["resample_rule"]

    # Build aggregation dictionary based on column presence and dtype compatibility
    agg_dict = {}
    col_aggs = {
        "EngineOilPressure": "mean",
        "EngineOilTemp": "mean",
        "HydrolicOilPress": "mean",
        "HydrolicOilTemp": "mean",
        "NoOfStrokes": "sum",
        "ConcreteVolume": "sum",
        # "EngineRunhrs": "max",
        "FuelLevel": "mean"
    }
    for col, aggfunc in col_aggs.items():
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            agg_dict[col] = aggfunc
    # Preserve Ignition if present (any dtype)
    if "Ignition" in df.columns:
        agg_dict["Ignition"] = "last"
    if not agg_dict:
        raise ValueError("No valid columns found for aggregation in feature engineering.")
    df_to_agg = df[list(agg_dict.keys())]
    agg = df_to_agg.resample(rule).agg(agg_dict).ffill()

    # deltas
    for c in ["EngineOilPressure", "EngineOilTemp", "HydrolicOilPress", "HydrolicOilTemp"]:
        if c in agg.columns:
            agg[f"{c}_diff"] = agg[c].diff()

    # rolling windows
    for w in cfg["features"]["rolling_windows"]:
        for c in ["EngineOilPressure", "EngineOilTemp",
                  "HydrolicOilPress", "HydrolicOilTemp",
                  "NoOfStrokes", "ConcreteVolume"]:
            if c in agg.columns:
                agg[f"{c}_rollmean_{w}"] = agg[c].rolling(
                    w, min_periods=max(1, w // 2)
                ).mean()
                agg[f"{c}_rollstd_{w}"] = agg[c].rolling(
                    w, min_periods=max(1, w // 2)
                ).std()

    # Add id columns and time column back (using first value in each window)
    agg_reset = agg.dropna().reset_index()
    for col in keep_cols:
        # For each resample window, take the first non-null id value
        agg_reset[col] = df[col].groupby(pd.Grouper(freq=rule)).first().reset_index(drop=True)
    # If Ignition is not numeric, add it back using 'last' in each window
    if "Ignition" in df.columns and "Ignition" not in agg_reset.columns:
        ignition_vals = df["Ignition"].groupby(pd.Grouper(freq=rule)).last().reset_index(drop=True)
        agg_reset["Ignition"] = ignition_vals
    # time_col is already present as index after reset_index
    return agg_reset


def build_features(df: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """Wrapper for pipeline usage."""
    cfg = cfg or Config()
    return resample_and_engineer(df, cfg)


def main(input_path: str = "data/processed/clean.csv",
         output_path: str = "data/processed/features.csv"):
    cfg = Config()
    df = pd.read_csv(input_path)
    feats = resample_and_engineer(df, cfg)
    feats.to_csv(output_path, index=False)
    logger.info(f"Feature set: {feats.shape} → {output_path}")


if __name__ == "__main__":
    main()
