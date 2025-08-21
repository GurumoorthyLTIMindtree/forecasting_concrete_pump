import logging
from pathlib import Path


def get_logger(name: str = "pdm") -> logging.Logger:
    logger = logging.getLogger(name)

    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    # Formatter
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    import sys
    # Console handler with UTF-8 encoding to avoid UnicodeEncodeError
    try:
        ch = logging.StreamHandler(open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1))
    except Exception:
        ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    Path("reports").mkdir(exist_ok=True)
    fh = logging.FileHandler("reports/pipeline.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
