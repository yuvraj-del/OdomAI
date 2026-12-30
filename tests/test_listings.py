import io
import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from http.client import IncompleteRead
from unittest import mock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

from backend import app as app_module
from backend import listings
from backend.listings import mileage_range, model_spellings, read_listing

CAMRY = {'manufacturer': 'toyota', 'model': 'camry', 'year': 2015, 'odometer': 80000}


def row(price=14000, miles=82000, model='Camry', trim='LE', **retail):
    return {'vehicle': {'year': 2015, 'make': 'Toyota', 'model': model, 'trim': trim},
            'retailListing': {'price': price, 'miles': miles, 'city': 'Austin', 'state': 'TX', 'dealer': 'A Dealer',
                              'vdp': 'https://dealer.example/1', 'primaryImage': 'https://photos.example/1.jpg', **retail}}


def reply(*rows):
    return lambda *args, **kwargs: io.BytesIO(json.dumps({'data': list(rows)}).encode())


def http_error(code):
    return HTTPError('https://api.auto.dev/listings', code, 'error', {}, None)


class ListingsTests(unittest.TestCase):
    def setUp(self):
        self.saved = {}
        listings.paused_until = 0.0
        self.addCleanup(setattr, listings, 'paused_until', 0.0)
        for patch in [
            mock.patch.dict(os.environ, {'AUTODEV_API_KEY': 'test-key'}),
            mock.patch.object(listings, 'get_saved_listings', side_effect=lambda key: self.saved.get(key)),
            mock.patch.object(listings, 'save_listings', side_effect=lambda key, rows, at: self.saved.update({key: (rows, at)})),
        ]:
            patch.start()
            self.addCleanup(patch.stop)

    def get(self, api, **car):
        with mock.patch.object(listings, 'urlopen', side_effect=api) as self.api:
            return app_module.app.test_client().get('/similar', query_string={**CAMRY, **car})

    def age_saved(self, **age):
        self.saved = {key: (rows, at - timedelta(**age)) for key, (rows, at) in self.saved.items()}

    def test_returns_median_and_closest_mileage_first(self):
        data = self.get(reply(row(16000, 99000), row(12000, 81000), row(14000, 70000))).get_json()
        self.assertEqual((data['count'], data['median_price'], data['prices']), (3, 14000, [12000, 14000, 16000]))
        self.assertEqual([car['miles'] for car in data['listings']], [81000, 70000, 99000])
        self.assertFalse(data['outdated'])

    def test_request_is_specific_and_keeps_the_key_out_of_the_url(self):
        self.get(reply(row()))
        request = self.api.call_args.args[0]
        query = parse_qs(urlparse(request.full_url).query)
        self.assertEqual(query['vehicle.year'], ['2014-2016'])
        self.assertEqual(query['retailListing.miles'], ['50000-110000'])
        self.assertNotIn('test-key', request.full_url)
        self.assertEqual(request.get_header('Authorization'), 'Bearer test-key')

    def test_second_search_uses_the_saved_result(self):
        self.get(reply(row()))
        self.get(reply(row()), odometer=84000)
        self.api.assert_not_called()

    def test_saved_result_is_refreshed_after_a_day(self):
        self.get(reply(row(14000)))
        self.age_saved(days=2)
        self.assertEqual(self.get(reply(row(15000))).get_json()['median_price'], 15000)

    def test_falls_back_to_the_saved_result_when_the_api_fails(self):
        for error in [TimeoutError(), IncompleteRead(b''), http_error(500), http_error(429), http_error(401)]:
            listings.paused_until, self.saved = 0.0, {}
            self.get(reply(row(14000)))
            self.age_saved(days=2)
            data = self.get(error).get_json()
            self.assertEqual((data['median_price'], data['outdated']), (14000, True), error)

    def test_very_old_result_is_not_shown(self):
        self.get(reply(row()))
        self.age_saved(days=15)
        self.assertEqual(self.get(TimeoutError()).status_code, 502)

    def test_only_temporary_failures_are_retried(self):
        self.assertEqual(self.get(http_error(500)).status_code, 502)
        self.assertEqual(self.api.call_count, 2)
        listings.paused_until = 0.0
        self.get(http_error(429))
        self.assertEqual(self.api.call_count, 1)

    def test_recovers_on_the_second_attempt(self):
        self.assertEqual(self.get([TimeoutError(), reply(row())()]).status_code, 200)

    def test_api_is_left_alone_after_a_failure(self):
        self.get(TimeoutError())
        self.assertEqual(self.get(reply(row())).status_code, 502)
        self.api.assert_not_called()

    def test_api_is_tried_again_after_the_pause(self):
        self.get(TimeoutError())
        with mock.patch.object(listings.time, 'monotonic', return_value=listings.paused_until + 1):
            self.assertEqual(self.get(reply(row())).status_code, 200)

    def test_works_without_a_database(self):
        with mock.patch.object(listings, 'get_saved_listings', side_effect=ValueError()), \
                mock.patch.object(listings, 'save_listings', side_effect=ValueError()):
            self.assertEqual(self.get(reply(row())).get_json()['count'], 1)

    def test_malformed_replies_are_reported(self):
        for body in [b'null', b'[]', b'{"data": null}', b'<html>']:
            listings.paused_until = 0.0
            self.assertEqual(self.get(lambda *a, **k: io.BytesIO(body)).status_code, 502, body)

    def test_unusable_and_wrong_model_rows_are_skipped(self):
        bad = [None, {}, {'vehicle': None, 'retailListing': None}, row(price=None), row(price=0), row(miles=None), row(model='Corolla')]
        self.assertEqual(self.get(reply(row(), *bad)).get_json()['count'], 1)

    def test_no_matches_is_not_an_error(self):
        data = self.get(reply()).get_json()
        self.assertEqual((data['count'], data['median_price'], data['listings']), (0, None, []))

    def test_unsafe_links_are_removed(self):
        car = read_listing(row(vdp='javascript:alert(1)', primaryImage='http://photos.example/1.jpg'), 'camry')
        self.assertIsNone(car['url'])
        self.assertIsNone(car['photo'])

    def test_bad_input_never_reaches_the_api(self):
        for car in [{'model': 'nope'}, {'manufacturer': ''}, {'year': 1900}, {'year': 'x'}, {'odometer': 5}, {'odometer': ''}]:
            self.assertEqual(self.get(reply(row()), **car).status_code, 400, car)
            self.api.assert_not_called()

    def test_feature_is_off_without_a_key(self):
        with mock.patch.dict(os.environ):
            del os.environ['AUTODEV_API_KEY']
            self.assertEqual(self.get(reply(row())).get_json(), {'enabled': False})
            self.api.assert_not_called()

    def test_catalog_names_match_how_dealers_write_them(self):
        self.assertIn('f-150', model_spellings('f 150').split(','))
        self.assertIn('rx 350', model_spellings('rx350').split(','))
        self.assertIn('1500', model_spellings('1500 slt').split(','))
        for model, dealer_model, trim in [('f 150', 'F-150', 'XLT'), ('rx350', 'RX 350', 'Base'), ('1500 slt', '1500', 'SLT')]:
            self.assertIsNotNone(read_listing(row(model=dealer_model, trim=trim), model), model)

    def test_mileage_range_never_goes_below_zero(self):
        self.assertEqual(mileage_range(1000), (0, 30000))


if __name__ == '__main__':
    unittest.main()
