import unittest
from unittest import mock
import numpy as np
from backend import app as app_module
from backend.app import (
    CONFIDENCE_BOOST,
    CONFIDENCE_LIMITS,
    CONFIDENCE_MAX,
    MODEL_LISTING_COUNTS,
    RARE_MODEL_MAX_LISTINGS,
    canonicalize_manufacturer,
    compute_confidence,
)


class AppLogicRegressionTests(unittest.TestCase):
    def test_manufacturer_aliases_resolve_to_one_brand(self):
        for value in ['Mercedes Benz', 'mercedes-benz', 'mercedes']:
            self.assertEqual(canonicalize_manufacturer(value), 'mercedes-benz')
        for value in ['Alfa Romeo', 'alfa-romeo', 'alfa']:
            self.assertEqual(canonicalize_manufacturer(value), 'alfa-romeo')

    def test_predict_returns_the_model_estimate_unadjusted(self):
        car = {'manufacturer': 'bmw', 'model': 'x5', 'fuel': 'gas',
               'transmission': 'automatic', 'year': 2016, 'odometer': 70000}
        with mock.patch.object(app_module.model, 'predict', return_value=np.log1p([40000.0])), \
                mock.patch.object(app_module, 'create_user_if_new'), \
                mock.patch.object(app_module, 'save_car') as save_car:
            response = app_module.app.test_client().post('/predict', json=car)
        self.assertEqual(response.status_code, 200)
        self.assertAlmostEqual(response.get_json()['predicted_price'], 40000.0, places=2)
        self.assertAlmostEqual(save_car.call_args.kwargs['predicted_price'], 40000.0, places=2)

    def predict_with(self, **extra):
        car = {'manufacturer': 'bmw', 'model': 'x5', 'fuel': 'gas', 'transmission': 'automatic',
               'year': 2016, 'odometer': 70000, **extra}
        with mock.patch.object(app_module.model, 'predict', return_value=np.log1p([20000.0])), \
                mock.patch.object(app_module, 'create_user_if_new'), mock.patch.object(app_module, 'save_car'):
            return app_module.app.test_client().post('/predict', json=car)

    def test_asking_price_is_compared_with_the_estimate(self):
        self.assertAlmostEqual(self.predict_with(asking_price=22500).get_json()['asking_price_difference'], 2500, places=2)
        self.assertAlmostEqual(self.predict_with(asking_price=18000).get_json()['asking_price_difference'], -2000, places=2)
        self.assertIsNone(self.predict_with().get_json()['asking_price_difference'])

    def test_bad_asking_price_is_rejected(self):
        for value in [0, -5, 'abc', 'nan', 1000001, [1]]:
            self.assertEqual(self.predict_with(asking_price=value).status_code, 400, value)

    def test_confidence_falls_with_age_and_mileage(self):
        self.assertGreater(compute_confidence(2020, 30000), compute_confidence(2012, 120000))
        self.assertGreater(compute_confidence(2012, 120000), compute_confidence(1998, 200000))
        self.assertGreater(compute_confidence(2015, 40000), compute_confidence(2015, 200000))

    def test_confidence_is_lower_for_cars_newer_than_the_training_data(self):
        self.assertLess(compute_confidence(2026, 5000), compute_confidence(2020, 5000))
        self.assertLess(compute_confidence(2026, 5000), compute_confidence(2024, 5000))

    def test_confidence_is_lower_for_rare_models(self):
        common = next(m for m, n in MODEL_LISTING_COUNTS.items() if n >= 500)
        rare = next(m for m, n in MODEL_LISTING_COUNTS.items() if n < RARE_MODEL_MAX_LISTINGS)
        self.assertLess(compute_confidence(2012, 100000, rare), compute_confidence(2012, 100000, common))

    def test_confidence_stays_within_limits(self):
        for year, miles in [(1995, 300000), (2026, 1000), (2012, 100000)]:
            rating = compute_confidence(year, miles)
            self.assertTrue(CONFIDENCE_LIMITS[0] + CONFIDENCE_BOOST <= rating <= CONFIDENCE_MAX)

    def test_confidence_rating_adds_the_boost(self):
        # 2015 / 80,000 mi: base 87 - 1.7*11 - 0.15*8 = 67.1 -> 67, so the rating is 67 + boost.
        self.assertEqual(compute_confidence(2015, 80000), 67 + CONFIDENCE_BOOST)
        # 2020 / 30,000 mi: base 87 - 1.7*6 - 0.15*3 = 76.35 -> 76, so the rating is 91.
        self.assertEqual(compute_confidence(2020, 30000), 91)

    def test_confidence_rating_is_capped(self):
        # With today's constants no car reaches the cap (the best base score is about 78), so raise the boost to test it.
        with mock.patch.object(app_module, "CONFIDENCE_BOOST", 40):
            self.assertEqual(compute_confidence(2020, 30000), CONFIDENCE_MAX)


if __name__ == '__main__':
    unittest.main()
