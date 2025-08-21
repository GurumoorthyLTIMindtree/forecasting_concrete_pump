from __future__ import annotations
import pandas as pd
from pathlib import Path
from .config import Config
from .utils.io import read_any, ensure_dirs, write_csv
from .utils.logging import get_logger
from .utils.time import choose_time_col, to_datetime_tz

logger = get_logger("load")

def load_data(input_path: str | Path, cfg: Config | None = None) -> pd.DataFrame:
    cfg = cfg or Config()
    df = read_any(input_path)
    time_col = choose_time_col(df, cfg.project["primary_time_cols"])
    df[time_col] = to_datetime_tz(df, time_col, cfg.project["time_zone"])
    df = df.sort_values(time_col).reset_index(drop=True)
    return df

def main(input_path: str | Path = "data/raw/telemetry.csv",
         output_path: str | Path = "data/interim/loaded.csv"):
    cfg = Config()
    ensure_dirs(cfg.paths["raw_dir"], cfg.paths["interim_dir"])
    df = load_data(input_path, cfg)
    write_csv(df, output_path)
    logger.info(f"Loaded {len(df):,} rows → {output_path}")

if __name__ == "__main__":
    main()
