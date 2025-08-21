from __future__ import annotations
import yaml
from pathlib import Path

class Config:
    def __init__(self, path: str | Path = "config.yaml"):
        with open(path, "r") as f:
            self._cfg = yaml.safe_load(f)

    def __getitem__(self, item):
        return self._cfg[item]

    @property
    def paths(self):
        return {k: Path(v) for k, v in self._cfg["paths"].items()}

    @property
    def project(self):
        return self._cfg["project"]

    def get(self, key, default=None):
        return self._cfg.get(key, default)
