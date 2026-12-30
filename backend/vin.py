import json
import re
from functools import lru_cache
from urllib.request import urlopen

NHTSA_URL = 'https://vpic.nhtsa.dot.gov/api/vehicles/DecodeVinValues/{}?format=json'
NHTSA_TIMEOUT_SECONDS = 8
# 17 characters; I, O and Q are never used because they look like 1 and 0.
VIN_PATTERN = re.compile(r'[A-HJ-NPR-Z0-9]{17}')


@lru_cache(maxsize=1024)
def fetch_vin(vin):
    """NHTSA's record for a VIN. Failed lookups raise, so they are not cached."""
    with urlopen(NHTSA_URL.format(vin), timeout=NHTSA_TIMEOUT_SECONDS) as response:
        reply = json.load(response)
    results = reply.get('Results') if isinstance(reply, dict) else None
    if not (isinstance(results, list) and results and isinstance(results[0], dict)):
        raise ValueError('unexpected NHTSA reply')
    return results[0]


def read_fuel(record):
    level = record.get('ElectrificationLevel') or ''
    # Mild hybrids are sold and priced as gas cars. "BEV" (battery electric) does not contain "HEV".
    if 'HEV' in level and 'Mild' not in level:
        return 'hybrid'
    primary = (record.get('FuelTypePrimary') or '').lower()
    for word, fuel in [('gasoline', 'gas'), ('flex', 'gas'), ('ethanol', 'gas'), ('diesel', 'diesel'), ('electric', 'electric')]:
        if word in primary:
            return fuel
    return None


def read_transmission(record):
    style = record.get('TransmissionStyle') or ''
    if not style:
        return None
    return 'manual' if 'Manual' in style and 'Automated' not in style else 'automatic'
