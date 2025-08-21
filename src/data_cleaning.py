import pandas as pd
import numpy as np
from .config import Config
from .utils.io import write_csv
from .utils.logging import get_logger

logger = get_logger("clean")


def find_uninformative_columns(df: pd.DataFrame, id_cols=None):
    """Identify columns that are all zero, all null, or have the same value."""
    id_cols = set(id_cols or [])
    zero_cols = [c for c in df.columns if c not in id_cols and pd.api.types.is_numeric_dtype(df[c]) and (df[c] == 0).all()]
    null_cols = [c for c in df.columns if c not in id_cols and df[c].isnull().all()]
    constant_cols = [c for c in df.columns if c not in id_cols and df[c].nunique(dropna=True) <= 1]
    # Remove duplicates
    all_uninformative = list(set(zero_cols + null_cols + constant_cols))
    return {
        "zero_cols": zero_cols,
        "null_cols": null_cols,
        "constant_cols": constant_cols,
        "all_uninformative": all_uninformative
    }


def find_uninformative_columns(df: pd.DataFrame, id_cols=None):
    """Identify columns that are all zero, all null, or have the same value."""
    id_cols = set(id_cols or [])
    zero_cols = [c for c in df.columns if c not in id_cols and pd.api.types.is_numeric_dtype(df[c]) and (df[c] == 0).all()]
    null_cols = [c for c in df.columns if c not in id_cols and df[c].isnull().all()]
    constant_cols = [c for c in df.columns if c not in id_cols and df[c].nunique(dropna=True) <= 1]
    # Remove duplicates
    all_uninformative = list(set(zero_cols + null_cols + constant_cols))
    return {
        "zero_cols": zero_cols,
        "null_cols": null_cols,
        "constant_cols": constant_cols,
        "all_uninformative": all_uninformative
    }


def drop_empty_and_constant(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Drop empty or constant columns based on config rules."""
    initial_cols = df.shape[1]


    # Always retain id columns
    id_cols = set(cfg.project.get("id_cols", []))

    # drop completely empty columns, except id_cols
    thresh = cfg["cleaning"].get("drop_empty_threshold", 1.0)
    empty_cols = [c for c in df.columns if df[c].isna().mean() >= thresh and c not in id_cols]
    df = df.drop(columns=empty_cols, errors="ignore")
    if empty_cols:
        logger.info(f"Dropped empty cols: {empty_cols}")

    # drop constant columns, except id_cols
    if cfg["cleaning"].get("drop_constant", True):
        const_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1 and c not in id_cols]
        df = df.drop(columns=const_cols, errors="ignore")
        if const_cols:
            logger.info(f"Dropped constant cols: {const_cols}")

    logger.info(f"Column reduction: {initial_cols} -> {df.shape[1]}")
    return df


def impute_values(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Fill missing values using forward fill, interpolation, median/mode."""
    df = df.copy()

    # Use time-based interpolation and ffill/bfill for all sensor columns except ID columns
    id_cols = cfg.project.get("id_cols", []) if hasattr(cfg, 'project') else []
    # List of sensor columns to impute
    sensor_cols = [
        'EngineOilPressure', 'EngineOilTemp', 'HydrolicOilPress', 'HydrolicOilTemp',
        'FuelLevel', 'ConcreteVolume', 'NoOfStrokes', 'Mains_KW_Hours',
        'RVoltage', 'YVoltage', 'BVoltage', 'KiloWatt', 'InternalBatteryLevel',
        'Latitude', 'Longitude'
    ]
    # Only keep columns present in df
    sensor_cols = [c for c in sensor_cols if c in df.columns and c not in id_cols]
    # Ensure datetime is parsed and sorted
    time_col = 'InstanceOccuringDateTime'
    if time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
        df = df.sort_values(time_col)
        df = df.set_index(time_col)
        for c in sensor_cols:
            df[c] = df[c].interpolate(method='time').ffill().bfill()
        df = df.reset_index()
    else:
        # fallback: just ffill/bfill
        for c in sensor_cols:
            df[c] = df[c].ffill().bfill()
    # For all other columns except ID columns, ffill/bfill
    cols_to_ffill = [c for c in df.columns if c not in id_cols and c not in sensor_cols]
    df[cols_to_ffill] = df[cols_to_ffill].ffill().bfill()
    return df


def clean_data(df: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """Full cleaning pipeline."""
    cfg = cfg or Config()
    df = drop_empty_and_constant(df, cfg)
    df = impute_values(df, cfg)
    # Find uninformative columns for reporting
    id_cols = cfg.project.get("id_cols", []) if hasattr(cfg, 'project') else []
    uninformative = find_uninformative_columns(df, id_cols)
    df.attrs["uninformative_cols"] = uninformative
    return df


def main(input_path: str = "data/interim/loaded.csv",
         output_path: str = "data/processed/clean.csv"):
    """Standalone execution for cleaning step."""
    cfg = Config()
    df = pd.read_csv(input_path)
    logger.info(f"Loaded raw dataset: {df.shape[0]} rows, {df.shape[1]} cols")

    df = clean_data(df, cfg)

    write_csv(df, output_path)
    logger.info(f"✅ Cleaned {df.shape[0]:,} rows, {df.shape[1]} cols → {output_path}")


if __name__ == "__main__":
    main()
