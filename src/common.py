"""Constantes et fonctions partagées du pipeline."""
from pathlib import Path
import json
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/f1_dataset.csv"
CLEANED = ROOT / "data/processed/cleaned.csv"
FEATURES = ROOT / "data/processed/features.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

KEYS = ["race_id", "driver_id"]
META = ["race_id", "season", "round", "race_date", "grand_prix",
        "driver_id", "driver_name", "constructor_name"]
TARGETS = ["finish_position", "result_order", "result_status",
           "race_points", "is_winner", "is_podium"]
TIME_COLUMNS = {"q1_time": "q1_seconds", "q2_time": "q2_seconds",
                "q3_time": "q3_seconds", "fp1_best_time": "fp1_seconds"}
CATEGORIES = ["driver_id", "constructor_id", "circuit_id", "circuit_type",
              "engine_manufacturer_id"]
BASE_NUMERIC = [
    "season", "round", "circuit_length_km", "circuit_turns", "driver_age",
    "grid_position", "qualifying_position", "fp1_position",
    "starts_from_pit_lane", "grid_position_missing",
    "q1_seconds", "q2_seconds", "q3_seconds", "fp1_seconds",
    "driver_points_previous_round", "driver_rank_previous_round",
    "constructor_points_previous_round", "constructor_rank_previous_round",
    "has_q1_time", "has_q2_time", "has_q3_time", "has_fp1_time",
]
GAP_COLUMNS = ["q1_gap_seconds", "q2_gap_seconds", "q3_gap_seconds", "fp1_gap_seconds"]


def load_params():
    with (ROOT / "params.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def numeric_features(use_session_gaps):
    return BASE_NUMERIC + (GAP_COLUMNS if use_session_gaps else [])


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def require_columns(df, columns):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"Colonnes obligatoires absentes : {missing}")
