import io
import unittest
from http.client import IncompleteRead
from unittest import mock
from backend import app as app_module
from backend.vin import fetch_vin, read_fuel, read_transmission

VIN = '5UXKR0C58G0P12345'
BMW = {'Make': 'BMW', 'Model': 'X5', 'Trim': 'xDrive35i', 'ModelYear': '2016', 'FuelTypePrimary': 'Gasoline',
       'ElectrificationLevel': '', 'TransmissionStyle': '', 'ErrorCode': '0'}


class VinTests(unittest.TestCase):
    def look_up(self, vin=VIN, **mock_args):
        with mock.patch.object(app_module, 'fetch_vin', **mock_args) as fetch:
            return app_module.app.test_client().get(f'/vin/{vin}'), fetch

    def test_known_car_is_matched_to_the_catalog(self):
        response, _ = self.look_up(return_value=BMW)
        self.assertEqual(response.get_json(), {
            'description': '2016 BMW X5', 'manufacturer': 'bmw', 'model': 'x5', 'year': 2016,
            'fuel': 'gas', 'transmission': None, 'possible_typo': False})

    def test_names_are_cleaned_before_matching(self):
        for make, model, trim, expected in [
            ('MERCEDES-BENZ', 'C-Class', 'C250', ('mercedes-benz', 'c class')),
            ('FORD', 'F-150', '', ('ford', 'f 150')),
            ('ALFA ROMEO', 'Giulia', '', ('alfa-romeo', 'giulia')),
            ('RAM', '1500', 'SLT', ('ram', '1500 slt')),
        ]:
            data = self.look_up(return_value={**BMW, 'Make': make, 'Model': model, 'Trim': trim})[0].get_json()
            self.assertEqual((data['manufacturer'], data['model']), expected)

    def test_unsupported_car_is_described_but_not_matched(self):
        data = self.look_up(return_value={**BMW, 'Make': 'FERRARI', 'Model': '488'})[0].get_json()
        self.assertEqual((data['description'], data['manufacturer'], data['model']), ('2016 FERRARI 488', None, None))

    def test_wrong_check_digit_is_flagged(self):
        for code, expected in [('1', True), ('1,11', True), ('0', False), ('11', False)]:
            self.assertEqual(self.look_up(return_value={**BMW, 'ErrorCode': code})[0].get_json()['possible_typo'], expected)

    def test_malformed_vin_never_reaches_nhtsa(self):
        for vin in ['123', VIN + '1', 'I' * 17, '5UXKR0C58G0P1234?', '5UXKR0C58G0P123%0A']:
            response, fetch = self.look_up(vin, return_value=BMW)
            self.assertEqual(response.status_code, 400, vin)
            fetch.assert_not_called()

    def test_unknown_vin_is_404(self):
        self.assertEqual(self.look_up(return_value={'Make': '', 'Model': None})[0].status_code, 404)

    def test_nhtsa_failure_is_reported_without_crashing(self):
        for error in [TimeoutError(), IncompleteRead(b''), ValueError()]:
            self.assertEqual(self.look_up(side_effect=error)[0].status_code, 502)

    def test_malformed_nhtsa_reply_is_reported_and_not_cached(self):
        fetch_vin.cache_clear()
        self.addCleanup(fetch_vin.cache_clear)
        for reply in [b'null', b'[]', b'{"Results": null}', b'{"Results": []}', b'{"Results": [null]}', b'<html>']:
            with mock.patch('backend.vin.urlopen', return_value=io.BytesIO(reply)):
                self.assertEqual(app_module.app.test_client().get(f'/vin/{VIN}').status_code, 502, reply)
        self.assertEqual(fetch_vin.cache_info().currsize, 0)

    def test_fuel_and_transmission(self):
        def fuel(primary, level=''):
            return read_fuel({'FuelTypePrimary': primary, 'ElectrificationLevel': level})
        self.assertEqual(fuel('Flexible Fuel Vehicle (FFV)'), 'gas')
        self.assertEqual(fuel('Gasoline', 'Mild HEV (Hybrid Electric Vehicle)'), 'gas')
        self.assertEqual(fuel('Gasoline', 'Strong HEV (Hybrid Electric Vehicle)'), 'hybrid')
        self.assertEqual(fuel('Electric', 'PHEV (Plug-in Hybrid Electric Vehicle)'), 'hybrid')
        self.assertEqual(fuel('Electric', 'BEV (Battery Electric Vehicle)'), 'electric')
        self.assertIsNone(fuel('Compressed Natural Gas (CNG)'))
        self.assertEqual(read_transmission({'TransmissionStyle': 'Manual/Standard'}), 'manual')
        self.assertEqual(read_transmission({'TransmissionStyle': 'Automated Manual Transmission (AMT)'}), 'automatic')
        self.assertIsNone(read_transmission({}))


if __name__ == '__main__':
    unittest.main()
