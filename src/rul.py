"""
Remaining Useful Life estimation.
"""

import pandas as pd
import numpy as np

def compute_rul(df: pd.DataFrame, id_col: str, time_col: str, failure_col: str) -> pd.DataFrame:
    """Adds RUL column to each asset's time series."""
    rul_df = df.copy()
    rul_df["RUL"] = 0.0

    for asset_id, group in rul_df.groupby(id_col):
        max_time = group[time_col].max()
        # Compute RUL as hours (float)
        rul_hours = (max_time - group[time_col]).dt.total_seconds() / 3600.0
        rul_df.loc[group.index, "RUL"] = rul_hours

    return rul_df
