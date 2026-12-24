"""Étape 3 : comparaison des modèles, entraînement et évaluation chronologique."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier, XGBRegressor, XGBRanker
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             mean_absolute_error, precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.common import (FEATURES, MODELS, REPORTS, META, TARGETS, CATEGORIES,
                        numeric_features, load_params, require_columns, write_json)


def split_data(df, cfg):
    """Respecter les saisons complètes et ne jamais ajuster sur 2025/2026."""
    end, val, test = (cfg[k] for k in ["train_end_year", "validation_year", "test_year"])
    if not end < val < test:
        raise ValueError("Il faut train_end_year < validation_year < test_year.")
    train = df[df.season <= end].copy()
    valid = df[df.season == val].copy()
    holdout = df[df.season == test].copy()
    if min(len(train), len(valid), len(holdout)) == 0:
        raise ValueError("Une des trois partitions est vide.")
    if len(train) + len(valid) + len(holdout) != len(df):
        raise ValueError("Certaines saisons ne sont pas affectées aux partitions.")
    race_sets = [set(part.race_id) for part in (train, valid, holdout)]
    if any(a & b for i, a in enumerate(race_sets) for b in race_sets[i+1:]):
        raise ValueError("Un Grand Prix figure dans plusieurs partitions.")
    return train, valid, holdout


def create_preprocessor(numeric, categorical):
    # Les NaN numériques (chronos absents, etc.) ne sont imputés qu'à ce stade.
    # Les indicateurs de présence permettent de conserver leur signification.
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
    ])
    # Matrice dense : les zéros du One-Hot ne sont pas des valeurs manquantes.
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ], sparse_threshold=0.0).set_output(transform="pandas")


def ranking_from_scores(df, scores, higher_better=False):
    """Un ordre 1..N par Grand Prix. En cas d'égalité, driver_id départage."""
    table = df[["race_id", "driver_id"]].copy()
    table["score"] = np.asarray(scores)
    table = table.sort_values(["race_id", "score", "driver_id"],
                              ascending=[True, not higher_better, True])
    table["rank"] = table.groupby("race_id").cumcount() + 1
    return table["rank"].reindex(df.index).astype(int)


def race_hit_rate(df, ranks, target, top_k):
    hits = (ranks.le(top_k) & df[target].eq(1)).groupby(df.race_id).sum()
    return float((hits / top_k).mean())


def fitted_candidates(cfg, classification):
    """Quatre ensembles d'arbres, tous configurés sur CPU."""
    n, lr, seed, jobs = (cfg[key] for key in
                          ["n_estimators", "learning_rate", "random_state", "n_jobs"])
    xgb = dict(n_estimators=n, learning_rate=lr, random_state=seed, n_jobs=jobs,
               tree_method="hist", device="cpu", verbosity=0, **cfg["xgboost"])
    lgbm = dict(n_estimators=n, learning_rate=lr, random_state=seed, n_jobs=jobs,
                deterministic=True, force_col_wise=True, verbosity=-1, **cfg["lightgbm"])
    cat = dict(iterations=n, learning_rate=lr, random_seed=seed, thread_count=jobs,
               task_type="CPU", verbose=False, allow_writing_files=False, **cfg["catboost"])
    rf = dict(n_estimators=n, random_state=seed, n_jobs=jobs, **cfg["random_forest"])
    if classification:
        return {
            "xgboost": XGBClassifier(objective="binary:logistic", eval_metric="logloss", **xgb),
            "lightgbm": LGBMClassifier(objective="binary", **lgbm),
            "catboost": CatBoostClassifier(loss_function="Logloss", **cat),
            "random_forest": RandomForestClassifier(**rf),
        }
    return {
        "xgboost": XGBRegressor(objective="reg:squarederror", **xgb),
        "lightgbm": LGBMRegressor(objective="regression", **lgbm),
        "catboost": CatBoostRegressor(loss_function="RMSE", **cat),
        "random_forest": RandomForestRegressor(**rf),
        # Modèle de learning-to-rank : comparaison entre pilotes d'une même course.
        "xgboost_ranker": XGBRanker(objective="rank:ndcg", ndcg_exp_gain=False, **xgb),
    }


def ranker_training_data(df, X):
    """Le ranker attend des groupes contigus et une pertinence élevée pour les bons rangs."""
    indices = np.argsort(df.race_id.to_numpy(), kind="stable")
    ordered = df.iloc[indices]
    groups = ordered.groupby("race_id", sort=False).size().to_numpy()
    relevance = (ordered.groupby("race_id")["result_order"].transform("max")
                 - ordered["result_order"]).astype(int)
    return X.iloc[indices], relevance.to_numpy(), groups



def predict_table(df, preprocessor, bundle):
    require_columns(df, META + bundle["features"])
    X = preprocessor.transform(df[bundle["features"]])
    result = df[META].copy()
    result["winner_probability"] = bundle["winner"].predict_proba(X)[:, 1]
    result["podium_probability"] = bundle["podium"].predict_proba(X)[:, 1]
    result["ranking_score"] = bundle["ranking"].predict(X)
    result["predicted_rank"] = ranking_from_scores(df, result["ranking_score"], bundle["ranking_higher_better"])
    result["predicted_winner"] = ranking_from_scores(df, result["winner_probability"], True).eq(1).astype(int)
    result["predicted_podium"] = ranking_from_scores(df, result["podium_probability"], True).le(3).astype(int)
    return result


def rounded(value):
    return round(float(value), 6)


def train_pipeline(df, params):
    cfg = params["train"]
    use_gaps = params["features"]["use_session_gaps"]
    num = numeric_features(use_gaps)
    columns = num + CATEGORIES
    require_columns(df, META + columns + TARGETS)
    if set(columns) & set(TARGETS):
        raise ValueError("Fuite de données : un résultat est utilisé comme entrée.")
    train, valid, test = split_data(df, cfg)

    preprocessor = create_preprocessor(num, CATEGORIES)
    # Fit uniquement sur les données d'entraînement. Le test n'intervient
    # ni dans l'ajustement du préprocesseur ni dans la sélection des modèles.
    X_train = preprocessor.fit_transform(train[columns])
    X_valid = preprocessor.transform(valid[columns])
    bundle = {"features": columns, "use_session_gaps": use_gaps}
    comparison = {}

    for name, label in [("winner", "is_winner"), ("podium", "is_podium")]:
        classifiers = fitted_candidates(cfg, classification=True)
        scores = {}
        top_k_scores = {}
        for candidate, model in classifiers.items():
            print(f"  Entraînement {name} / {candidate}", flush=True)
            model.fit(X_train, train[label])
            probability = model.predict_proba(X_valid)[:, 1]
            scores[candidate] = float(average_precision_score(valid[label], probability))
            ranks = ranking_from_scores(valid, probability, higher_better=True)
            top_k_scores[candidate] = rounded(race_hit_rate(valid, ranks, label, 1 if name == "winner" else 3))
        best = max(scores, key=scores.get)
        bundle[name] = classifiers[best]
        comparison[name] = {"selection_metric": "average_precision", "selected": best,
                            "validation_scores": {k: rounded(v) for k, v in scores.items()},
                            "validation_top_k": top_k_scores}
        print(f"{name} : {best} (AP validation = {scores[best]:.4f})")

    regressors = fitted_candidates(cfg, classification=False)
    scores = {}
    for candidate, model in regressors.items():
        print(f"  Entraînement ranking / {candidate}", flush=True)
        is_ranker = candidate == "xgboost_ranker"
        if is_ranker:
            ranked_X, relevance, groups = ranker_training_data(train, X_train)
            model.fit(ranked_X, relevance, group=groups)
        else:
            model.fit(X_train, train["result_order"])
        rank = ranking_from_scores(valid, model.predict(X_valid), higher_better=is_ranker)
        scores[candidate] = float(mean_absolute_error(valid["result_order"], rank))
    best = min(scores, key=scores.get)
    bundle["ranking"] = regressors[best]
    bundle["ranking_higher_better"] = best == "xgboost_ranker"
    comparison["ranking"] = {"selection_metric": "race_rank_mae", "selected": best,
                             "validation_scores": {k: rounded(v) for k, v in scores.items()}}
    bundle["selected_models"] = {name: result["selected"] for name, result in comparison.items()}
    print(f"ranking : {best} (MAE validation = {scores[best]:.4f})")

    # Seulement maintenant, utilisation du jeu de test.
    pred = predict_table(test, preprocessor, bundle)
    grid_rank = ranking_from_scores(test, test["grid_position"].fillna(999))
    winner_rank = ranking_from_scores(test, pred["winner_probability"], True)
    podium_rank = ranking_from_scores(test, pred["podium_probability"], True)
    metrics = {
        "data": {"train_rows": len(train), "validation_rows": len(valid), "test_rows": len(test),
                 "test_races": int(test.race_id.nunique())},
        "winner": {
            "average_precision": rounded(average_precision_score(test.is_winner, pred.winner_probability)),
            "roc_auc": rounded(roc_auc_score(test.is_winner, pred.winner_probability)),
            "brier": rounded(brier_score_loss(test.is_winner, pred.winner_probability)),
            "race_top1_accuracy": rounded(race_hit_rate(test, winner_rank, "is_winner", 1)),
            "grid_baseline_top1": rounded(race_hit_rate(test, grid_rank, "is_winner", 1)),
        },
        "podium": {
            "average_precision": rounded(average_precision_score(test.is_podium, pred.podium_probability)),
            "roc_auc": rounded(roc_auc_score(test.is_podium, pred.podium_probability)),
            "brier": rounded(brier_score_loss(test.is_podium, pred.podium_probability)),
            "race_top3_precision": rounded(race_hit_rate(test, podium_rank, "is_podium", 3)),
            "grid_baseline_top3": rounded(race_hit_rate(test, grid_rank, "is_podium", 3)),
        },
        "ranking": {
            "mae_positions": rounded(mean_absolute_error(test.result_order, pred.predicted_rank)),
            "grid_baseline_mae": rounded(mean_absolute_error(test.result_order, grid_rank)),
        },
    }

    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    # Compression faible : artefacts plus légers et transférables avec DVC.
    joblib.dump(preprocessor, MODELS / "preprocessor.pkl", compress=3)
    joblib.dump(bundle, MODELS / "model.pkl", compress=3)
    write_json(REPORTS / "metrics.json", metrics)
    write_json(REPORTS / "model_selection.json", comparison)

    pred["grid_baseline_rank"] = grid_rank
    for target in TARGETS:
        pred[target] = test[target]
    pred.sort_values(["season", "round", "predicted_rank"]).to_csv(
        REPORTS / "predictions.csv", index=False, lineterminator="\n", float_format="%.8f")
    for name, label, prob in [
        ("winner", "is_winner", "winner_probability"),
        ("podium", "is_podium", "podium_probability"),
    ]:
        precision, recall, _ = precision_recall_curve(test[label], pred[prob])
        pd.DataFrame({"recall": recall, "precision": precision}).to_csv(
            REPORTS / f"{name}_pr.csv", index=False, lineterminator="\n")
    ranking = pd.DataFrame({
        "round": test["round"],
        "model_mae": (pred.predicted_rank - test.result_order).abs(),
        "grid_mae": (grid_rank - test.result_order).abs(),
    }).groupby("round", as_index=False).mean()
    ranking.to_csv(REPORTS / "ranking.csv", index=False, lineterminator="\n")
    return metrics


def main():
    metrics = train_pipeline(pd.read_csv(FEATURES), load_params())
    import json
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
