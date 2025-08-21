from __future__ import annotations
import pandas as pd
import numpy as np
from .config import Config
from .utils.logging import get_logger

logger = get_logger("labeling")


def build_failure_labels(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Creates a binary label if any error code occurs within the next horizon hours.
    
    Args:
        df (pd.DataFrame): Input data with a time column and error codes.
        cfg (Config): Config object containing horizon_hours and column names.

    Returns:
        pd.DataFrame: DataFrame with an added `failure_label` column.
    """
    # Extract config
    time_col = getattr(cfg, "time_column", "InstanceOccuringDateTime")
    error_col = getattr(cfg, "error_column", "ErrorCode")
    horizon = pd.Timedelta(hours=getattr(cfg, "horizon_hours", 24))

    # Ensure time column exists
    if time_col not in df.columns:
        raise ValueError(
            f"Missing required time column '{time_col}' in DataFrame: {df.columns.tolist()}"
        )

    # Handle missing error column gracefully
    if error_col not in df.columns:
        logger.warning(
            f"[WARNING] Column '{error_col}' not found after cleaning. Assigning all failure_label = 0"
        )
        df = df.copy()
        df["failure"] = 0
        return df

    logger.info(f"Building failure labels using horizon={horizon}")

    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.sort_values(time_col).reset_index(drop=True)

    # Initialize labels
    df["failure"] = 0

    # Create a boolean flag where errors occur
    df["error_flag"] = (df[error_col] > 0).astype(int)

    # Collect error event times
    error_times = df.loc[df["error_flag"] == 1, time_col]

    if not error_times.empty:
        for err_time in error_times:
            mask = (df[time_col] >= err_time - horizon) & (df[time_col] < err_time)
            df.loc[mask, "failure"] = 1

    df = df.drop(columns=["error_flag"])

    logger.info("✅ Failure labels created successfully")
    logger.debug(f"Label distribution: {df['failure'].value_counts().to_dict()}")

    return df
