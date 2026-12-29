import unittest
import pandas as pd
from backend.app import TRAINING_REFERENCE_YEAR, model_columns
from training.train import COLUMNS, FEATURES, REFERENCE_YEAR, build_features, clean, clean_model_name, fix_manufacturer


class TrainingTests(unittest.TestCase):
    def test_training_and_app_agree_on_features(self):
        self.assertEqual(REFERENCE_YEAR, TRAINING_REFERENCE_YEAR)
        self.assertEqual(FEATURES, list(model_columns))

    def test_model_name_variants_collapse(self):
        for name in ['f150', 'f 150', 'f-150 4x4', 'ford f150 truck']:
            self.assertEqual(clean_model_name(name), clean_model_name('f-150'))
        self.assertEqual(clean_model_name('camry sedan 4d'), 'camry')

    def test_name_made_only_of_removed_words_is_kept(self):
        self.assertEqual(clean_model_name('truck'), 'truck')

    def test_misfiled_make_is_corrected(self):
        self.assertEqual(fix_manufacturer('chevrolet', 'honda civic'), 'honda')
        self.assertEqual(fix_manufacturer('bmw', 'x5'), 'bmw')

    def test_clean_drops_bad_prices_duplicates_and_rare_models(self):
        def row(price, model, odometer):
            return [price, 2015, 'Toyota', model, 'gas', odometer, 'automatic']
        good = [row(9000, 'Camry', 50000 + i) for i in range(30)]
        bad = [good[0], row(1, 'Camry', 60000), row(9000, 'Camry', None), row(9000, 'Supra', 60000)]
        cleaned = clean(pd.DataFrame(good + bad, columns=COLUMNS))
        self.assertEqual(len(cleaned), 30)
        self.assertEqual(set(cleaned['model']), {'camry'})

    def test_features_match_the_app_formula(self):
        car = pd.DataFrame([[9000, 2015, 'toyota', 'camry', 'gas', 60000, 'automatic']], columns=COLUMNS)
        features = build_features(car).iloc[0]
        self.assertEqual(features['age'], 11)
        self.assertEqual(features['miles_per_year'], 5000)


if __name__ == '__main__':
    unittest.main()
