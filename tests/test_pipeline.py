"""Tests unitaires : données, transformation, absence de fuite et classement."""
import unittest
import pandas as pd
from src.common import RAW, TARGETS, CATEGORIES, numeric_features, load_params
from src.data.process import clean_data, time_to_seconds
from src.features.build_features import build_features
from src.models.train import (ranking_from_scores, split_data, create_preprocessor, ranker_training_data, fitted_candidates)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = load_params()
        cls.raw = pd.read_csv(RAW)
        cls.cleaned, cls.quality = clean_data(cls.raw)
        cls.gaps = cls.params["features"]["use_session_gaps"]
        cls.features = build_features(cls.cleaned, cls.gaps)
        cls.columns = numeric_features(cls.gaps) + CATEGORIES

    def test_chronos(self):
        self.assertAlmostEqual(time_to_seconds("1:30.031"), 90.031)
        self.assertAlmostEqual(time_to_seconds("54.620"), 54.620)
        self.assertTrue(pd.isna(time_to_seconds(None)))
        with self.assertRaises(ValueError):
            time_to_seconds("1:65.000")

    def test_integrity(self):
        self.assertFalse(self.cleaned.duplicated(["race_id", "driver_id"]).any())
        self.assertEqual(len(self.raw), self.quality["rows_before"])
        self.assertEqual(len(self.cleaned), self.quality["rows_after"])
        self.assertTrue(self.cleaned.groupby("race_id").is_winner.sum().eq(1).all())
        self.assertTrue(self.cleaned.groupby("race_id").is_podium.sum().eq(3).all())

    def test_no_leakage(self):
        self.assertFalse(set(self.columns) & set(TARGETS))
        changed = self.cleaned.copy()
        # Modifier les résultats : les variables d'entrée ne doivent pas bouger.
        changed["result_order"] = 99
        changed["finish_position"] = 99
        changed["race_points"] = 999
        changed["result_status"] = "UNKNOWN"
        changed["is_winner"] = 0
        changed["is_podium"] = 0
        pd.testing.assert_frame_equal(self.features[self.columns],
                                      build_features(changed, self.gaps)[self.columns])

    def test_split(self):
        train, val, test = split_data(self.features, self.params["train"])
        self.assertLess(train.season.max(), val.season.min())
        self.assertLess(val.season.max(), test.season.min())
        self.assertFalse(set(train.race_id) & set(val.race_id))
        self.assertFalse(set(train.race_id) & set(test.race_id))
        self.assertFalse(set(val.race_id) & set(test.race_id))

    def test_unseen_category(self):
        train, _, test = split_data(self.features, self.params["train"])
        num = numeric_features(self.gaps)
        prep = create_preprocessor(num, CATEGORIES)
        first = prep.fit_transform(train[self.columns])
        example = test[self.columns].head(2).copy()
        example["driver_id"] = "nouveau-pilote"
        transformed = prep.transform(example)
        self.assertEqual(transformed.shape, (2, first.shape[1]))

    def test_ranker_groups(self):
        df = pd.DataFrame({"race_id": [2, 1, 2, 1, 2], "result_order": [2, 1, 1, 2, 3]})
        X = pd.DataFrame({"feature": [20, 10, 21, 11, 22]})
        ordered, relevance, groups = ranker_training_data(df, X)
        self.assertEqual(groups.tolist(), [2, 3])
        self.assertEqual(ordered["feature"].tolist(), [10, 11, 20, 21, 22])
        self.assertEqual(relevance.tolist(), [1, 0, 1, 2, 0])

    def test_model_candidates(self):
        classifiers = fitted_candidates(self.params["train"], classification=True)
        rankers = fitted_candidates(self.params["train"], classification=False)
        expected = {"xgboost", "lightgbm", "catboost", "random_forest"}
        self.assertEqual(set(classifiers), expected)
        self.assertEqual(set(rankers), expected | {"xgboost_ranker"})

    def test_ranking(self):
        df = pd.DataFrame({"race_id": [1, 1, 1, 2, 2], "driver_id": list("abcab")})
        ranks = ranking_from_scores(df, [.5, .8, .2, .1, .9], True)
        self.assertEqual(ranks.tolist(), [2, 1, 3, 2, 1])


if __name__ == "__main__":
    unittest.main()
