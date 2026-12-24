"""Démo CLI : prédire un GP à partir des variables connues avant son départ."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from src.common import FEATURES, MODELS, ROOT
from src.data.process import clean_data
from src.features.build_features import build_features
from src.models.train import predict_table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--input", type=Path, default=FEATURES,
                   help="CSV de features, ou CSV brut pré-course si --raw est présent.")
    p.add_argument("--raw", action="store_true", help="Nettoyer et construire les features de l'entrée brute.")
    p.add_argument("--output", type=Path, default=ROOT / "predictions_local.csv")
    args = p.parse_args()

    # Charger uniquement des modèles produits par votre propre pipeline (pickle de confiance).
    preprocessor = joblib.load(MODELS / "preprocessor.pkl")
    bundle = joblib.load(MODELS / "model.pkl")
    df = pd.read_csv(args.input)
    df = df[df.season.eq(args.season) & df["round"].eq(args.round)].copy()
    if df.empty:
        p.error("Grand Prix introuvable dans le CSV fourni.")
    if df.race_id.nunique() != 1 or df.driver_id.duplicated().any() or len(df) < 3:
        p.error("Fournir les pilotes d'un seul GP, sans doublons, au moins trois entrées.")
    if args.raw:
        df, _ = clean_data(df, check_complete_results=False)
        df = build_features(df, bundle["use_session_gaps"])
    out = predict_table(df, preprocessor, bundle).sort_values("predicted_rank")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, lineterminator="\n", float_format="%.8f")
    print(out[["predicted_rank", "driver_name", "constructor_name",
               "winner_probability", "podium_probability",
               "predicted_winner", "predicted_podium"]].to_string(index=False,
               float_format=lambda x: f"{x:.3f}"))
    print(f"\nPrédictions écrites dans {args.output}.")
    print("Les trois modèles sont indépendants : les probabilités ne sont pas normalisées par GP.")


if __name__ == "__main__":
    main()
