from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
PREDICTIONS = DATA / "predictions"
MODELS = ROOT / "models"


@dataclass(frozen=True)
class Station:
    code: str
    city: str
    ghcn_id: str
    lat: float
    lon: float
    tz: str
    kalshi_series: str | None = None


def load_config(path: Path = ROOT / "config" / "stations.yaml") -> tuple[str, list[Station]]:
    cfg = yaml.safe_load(path.read_text())
    stations = [Station(**s) for s in cfg["stations"]]
    return cfg["target_date"], stations
