import pandas as pd
import numpy as np

def segment_cycles(df, ignition_col="Ignition", volume_col="ConcreteVolume", time_col="InstanceOccuringDateTime"):
    """
    Segment the data into cycles where the pump is ON and delivering concrete.
    Returns a DataFrame with a 'cycle_id' column.
    """
    # Ensure correct types
    df = df.copy()
    df[ignition_col] = df[ignition_col].astype(int)
    df[volume_col] = df[volume_col].fillna(0)
    # A cycle starts when Ignition goes from 0 to 1 and volume > 0
    is_cycle = (df[ignition_col] == 1) & (df[volume_col] > 0)
    # Identify cycle boundaries
    cycle_start = (is_cycle & (~is_cycle.shift(1, fill_value=False))).cumsum()
    df["cycle_id"] = np.where(is_cycle, cycle_start, np.nan)
    df["cycle_id"] = df["cycle_id"].ffill().where(is_cycle)
    return df

def cycle_kpis(df, time_col="InstanceOccuringDateTime", volume_col="ConcreteVolume", strokes_col="NoOfStrokes"):
    """
    Compute KPIs for each cycle: start/end, duration, concrete delivered, strokes, avg/max pressures/temps.
    Returns a DataFrame with one row per cycle.
    """
    group = df.dropna(subset=["cycle_id"]).groupby("cycle_id")
    summary = group.agg(
        start_time=(time_col, "first"),
        end_time=(time_col, "last"),
        duration_s=(time_col, lambda x: (x.max() - x.min()).total_seconds()),
        concrete_delivered=(volume_col, "sum"),
        strokes=(strokes_col, "sum"),
        avg_engine_pressure=("EngineOilPressure", "mean"),
        max_engine_temp=("EngineOilTemp", "max"),
        avg_hydro_pressure=("HydrolicOilPress", "mean"),
        max_hydro_temp=("HydrolicOilTemp", "max"),
    )
    summary = summary.reset_index()
    return summary

# Example usage:
# df = pd.read_csv("data/raw/telemetry.csv", parse_dates=["InstanceOccuringDateTime"])
# df = segment_cycles(df)
# cycle_summary = cycle_kpis(df)
# print(cycle_summary.head())
