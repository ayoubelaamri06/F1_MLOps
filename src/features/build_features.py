"""Étape 2 : création de variables disponibles avant le départ."""
import pandas as pd
from src.common import (CLEANED, FEATURES, META, TARGETS, CATEGORIES, TIME_COLUMNS,
                        numeric_features, load_params, require_columns)


def build_features(df, use_session_gaps=True):
    df = df.copy()
    birth = pd.to_datetime(df["driver_birth_date"], errors="raise")
    race_date = pd.to_datetime(df["race_date"], errors="raise")
    # Années révolues à la date du GP.
    before_birthday = (race_date.dt.month < birth.dt.month) | (
        (race_date.dt.month == birth.dt.month) & (race_date.dt.day < birth.dt.day))
    df["driver_age"] = race_date.dt.year - birth.dt.year - before_birthday.astype(int)
    df["starts_from_pit_lane"] = df["grid_position_text"].eq("PL").fillna(False).astype(int)
    df["grid_position_missing"] = df["grid_position"].isna().astype(int)

    for col in TIME_COLUMNS.values():
        session = col.removesuffix("_seconds")
        df[f"has_{session}_time"] = df[col].notna().astype(int)
        if use_session_gaps:
            # Tous les chronos de la session sont connus avant la course.
            df[f"{session}_gap_seconds"] = df[col] - df.groupby("race_id")[col].transform("min")
    inputs = numeric_features(use_session_gaps) + CATEGORIES
    require_columns(df, META + inputs)
    assert not set(TARGETS) & set(inputs), "Fuite de données"
    # Métadonnées pour l'affichage + liste blanche des features + cibles séparées.
    cols = list(dict.fromkeys(META + inputs + [c for c in TARGETS if c in df]))
    return df[cols].copy()


def main():
    df = build_features(pd.read_csv(CLEANED), load_params()["features"]["use_session_gaps"])
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES, index=False, lineterminator="\n")
    print(f"Feature engineering : {len(df)} lignes, {len(df.columns)} colonnes.")


if __name__ == "__main__":
    main()
