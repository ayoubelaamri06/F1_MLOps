"""Étape 1 : contrôle qualité, nettoyage et conversion des types."""
import re
import pandas as pd
from src.common import (RAW, CLEANED, REPORTS, KEYS, TARGETS, TIME_COLUMNS,
                        load_params, require_columns, write_json)

NUMERIC_COLUMNS = [
    "race_id", "season", "round", "circuit_length_km", "circuit_turns",
    "grid_position", "qualifying_position", "fp1_position",
    "driver_points_previous_round", "driver_rank_previous_round",
    "constructor_points_previous_round", "constructor_rank_previous_round",
    "finish_position", "result_order", "race_points", "is_winner", "is_podium"
]
TEXT_COLUMNS = [
    "grand_prix", "circuit_id", "circuit_name", "circuit_country", "circuit_type",
    "driver_id", "driver_name", "driver_nationality", "constructor_id",
    "constructor_name", "engine_manufacturer_id", "grid_position_text", "result_status"
]
DATE_COLUMNS = ["race_date", "driver_birth_date"]


def time_to_seconds(value):
    """F1DB emploie m:ss.sss ou ss.sss (tours de moins d'une minute)."""
    if pd.isna(value):
        return float("nan")
    value = str(value).strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        seconds = float(value)
    elif re.fullmatch(r"\d+:\d{2}(?:\.\d+)?", value):
        m, s = value.split(":")
        if float(s) >= 60:
            raise ValueError(f"Chrono non valide : {value}")
        seconds = 60 * int(m) + float(s)
    else:
        raise ValueError(f"Chrono non reconnu : {value}")
    if seconds <= 0:
        raise ValueError(f"Chrono non positif : {value}")
    return seconds


def clean_data(raw, check_complete_results=True):
    # Les résultats sont conservés quand ils existent, mais optionnels en inférence.
    required = [c for c in NUMERIC_COLUMNS + TEXT_COLUMNS if c not in TARGETS]
    require_columns(raw, required + DATE_COLUMNS + list(TIME_COLUMNS))
    if check_complete_results:
        require_columns(raw, TARGETS)
    df = raw.copy()
    initial_rows = len(df)
    missing_before = {c: int(v) for c, v in df.isna().sum().items()}

    for c in TEXT_COLUMNS:
        if c in df:
            df[c] = df[c].astype("string").str.strip().replace("", pd.NA)
    for c in NUMERIC_COLUMNS:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="raise")
    for c in DATE_COLUMNS:
        df[c] = pd.to_datetime(df[c], format="%Y-%m-%d", errors="raise")
    for source, output in TIME_COLUMNS.items():
        df[output] = df[source].map(time_to_seconds)
    df = df.drop(columns=list(TIME_COLUMNS))

    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()
    identity = KEYS + ["season", "round", "race_date", "constructor_id", "circuit_id"]
    if df[identity].isna().any().any():
        raise ValueError("Un identifiant ou une date de course est manquant.")
    if df.duplicated(KEYS).any():
        raise ValueError("Doublons contradictoires de (race_id, driver_id).")
    if not df["season"].eq(df["race_date"].dt.year).all():
        raise ValueError("Incohérence entre saison et date.")
    for col in ["grid_position", "qualifying_position", "fp1_position"]:
        if (df[col].dropna() <= 0).any():
            raise ValueError(f"Position non positive : {col}")

    if check_complete_results:
        if df[["result_order", "is_winner", "is_podium"]].isna().any().any():
            raise ValueError("Une cible obligatoire est manquante.")
        if not df["is_winner"].isin([0, 1]).all() or not df["is_podium"].isin([0, 1]).all():
            raise ValueError("Cibles binaires invalides.")
        if not df["is_winner"].eq(df["finish_position"].eq(1).astype(int)).all():
            raise ValueError("Incohérence entre victoire et classement officiel.")
        if not df["is_podium"].eq(df["finish_position"].isin([1, 2, 3]).astype(int)).all():
            raise ValueError("Incohérence entre podium et classement officiel.")
        for race_id, race in df.groupby("race_id"):
            if race.is_winner.sum() != 1 or race.is_podium.sum() != 3:
                raise ValueError(f"Résultats incomplets pour le Grand Prix {race_id}.")
            if sorted(race.result_order.tolist()) != list(range(1, len(race) + 1)):
                raise ValueError(f"Ordre des résultats incohérent pour {race_id}.")

    df = df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    # Ne pas inventer de temps Q2/Q3, de rang ou de résultat. L'imputation
    # statistique des variables d'entrée sera apprise sur le train uniquement.
    quality = {
        "rows_before": initial_rows, "rows_after": len(df),
        "exact_duplicates_removed": duplicates,
        "missing_before": missing_before,
        "missing_after": {c: int(v) for c, v in df.isna().sum().items()},
    }
    return df, quality


def main():
    df, quality = clean_data(pd.read_csv(RAW), load_params()["process"]["check_complete_results"])
    CLEANED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEANED, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    write_json(REPORTS / "data_quality.json", quality)
    print(f"Nettoyage : {quality['rows_before']} -> {len(df)} lignes ; "
          f"{quality['exact_duplicates_removed']} doublons supprimés.")


if __name__ == "__main__":
    main()
