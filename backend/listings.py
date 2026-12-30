"""Similar cars for sale now, from Auto.dev.

A result is saved in PostgreSQL and reused for a day, because the free plan allows 1,000 calls a month and
Render's free server forgets anything kept in memory when it sleeps. If Auto.dev fails, the last saved result
is shown with its date.
"""
import json
import logging
import os
import re
import statistics
import time
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from backend.db import get_saved_listings, save_listings
from training.train import clean_model_name

logger = logging.getLogger(__name__)

API_URL = 'https://api.auto.dev/listings'
TIMEOUT_SECONDS = 5
ATTEMPTS = 2
FRESH_FOR = timedelta(days=1)
# Older than this, a saved result says little about today's prices.
USABLE_FOR = timedelta(days=14)
# After a failure, leave the API alone briefly so visitors do not all wait for it to time out.
PAUSE_SECONDS = 60
MILEAGE_STEP = 20000
SHOWN = 6

paused_until = 0.0


class ListingsUnavailable(Exception):
    pass


def is_enabled():
    return bool(os.environ.get('AUTODEV_API_KEY'))


def model_spellings(model):
    """Ways Auto.dev may write a catalog name: "f 150" is F-150, "rx350" is RX 350, "1500 slt" is 1500 with trim SLT."""
    split = re.sub(r'([a-z])(\d)', r'\1 \2', model)
    names = [model, model.replace(' ', '-'), split, split.replace(' ', '-'), model.rsplit(' ', 1)[0]]
    return ','.join(dict.fromkeys(names))


def mileage_range(odometer):
    """A wide band around the car, in steps so that nearby mileages share one saved result."""
    middle = int(round(odometer / MILEAGE_STEP)) * MILEAGE_STEP
    return max(0, middle - 1.5 * MILEAGE_STEP), middle + 1.5 * MILEAGE_STEP


def call_api(params):
    request = Request(f'{API_URL}?{urlencode(params)}', headers={
        'Authorization': f"Bearer {os.environ['AUTODEV_API_KEY']}",
        'Accept': 'application/json',
        'User-Agent': 'used-car-price-app/1.0',
    })
    for attempt in range(ATTEMPTS):
        try:
            with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return json.load(response)
        except (OSError, HTTPException, ValueError) as e:
            # A refused request (bad key, used-up allowance) will be refused again, so only retry other failures.
            refused = isinstance(e, HTTPError) and e.code < 500
            if refused or attempt == ATTEMPTS - 1:
                raise ListingsUnavailable(f'HTTP {e.code}' if isinstance(e, HTTPError) else type(e).__name__) from e


def web_link(value, schemes):
    return value if isinstance(value, str) and value.startswith(schemes) else None


def read_listing(row, model):
    """One listing in the shape the page needs, or None if it is unusable or a different model."""
    try:
        vehicle, retail = row['vehicle'], row['retailListing']
        name, trim = str(vehicle['model']), str(vehicle.get('trim') or '')
        price, miles, year = float(retail['price']), float(retail['miles']), int(vehicle['year'])
        make = str(vehicle['make'])
    except (KeyError, TypeError, ValueError):
        return None
    cleaned = clean_model_name(name.lower().strip()), clean_model_name(f'{name} {trim}'.lower().strip())
    if model not in cleaned or not 1000 <= price <= 1000000 or miles < 0:
        return None
    return {
        'title': f'{year} {make} {name}',
        'trim': trim,
        'price': round(price),
        'miles': round(miles),
        'place': ', '.join(str(retail[key]) for key in ('city', 'state') if retail.get(key)),
        'dealer': str(retail.get('dealer') or ''),
        'url': web_link(retail.get('vdp'), ('https://', 'http://')),
        'photo': web_link(retail.get('primaryImage'), ('https://',)),
    }


def search(manufacturer, model, year, odometer):
    low, high = mileage_range(odometer)
    reply = call_api({
        'vehicle.make': ','.join(dict.fromkeys([manufacturer, manufacturer.replace('-', ' ')])),
        'vehicle.model': model_spellings(model),
        'vehicle.year': f'{year - 1}-{year + 1}',
        'retailListing.miles': f'{low:.0f}-{high:.0f}',
        'retailListing.used': 'true',
        'limit': 20,
    })
    rows = reply.get('data') if isinstance(reply, dict) else None
    if not isinstance(rows, list):
        raise ListingsUnavailable('unexpected reply')
    return [listing for listing in (read_listing(row, model) for row in rows) if listing]


def find_similar(manufacturer, model, year, odometer):
    """Returns (listings, when they were fetched). Raises ListingsUnavailable if there is nothing to show."""
    global paused_until
    now = datetime.now(timezone.utc)
    key = f'{manufacturer}|{model}|{year}|{mileage_range(odometer)[1]:.0f}'
    try:
        saved = get_saved_listings(key)
    except Exception as e:
        logger.warning('Could not read saved listings: %s', type(e).__name__)
        saved = None
    if saved and now - saved[1] < FRESH_FOR:
        return saved

    try:
        if time.monotonic() < paused_until:
            raise ListingsUnavailable('paused after a recent failure')
        listings = search(manufacturer, model, year, odometer)
    except ListingsUnavailable as e:
        logger.warning('Auto.dev listings unavailable: %s', e)
        if time.monotonic() >= paused_until:
            paused_until = time.monotonic() + PAUSE_SECONDS
        if saved and now - saved[1] < USABLE_FOR:
            return saved
        raise

    try:
        save_listings(key, listings, now)
    except Exception as e:
        logger.warning('Could not save listings: %s', type(e).__name__)
    return listings, now


def summarize(listings, odometer):
    prices = [listing['price'] for listing in listings]
    return {
        'count': len(listings),
        'median_price': round(statistics.median(prices)) if prices else None,
        'prices': sorted(prices),
        'miles_range': mileage_range(odometer),
        'listings': sorted(listings, key=lambda listing: abs(listing['miles'] - odometer))[:SHOWN],
    }
