import logging
import re
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import uuid
from dotenv import load_dotenv
from backend.db import init_db, close_db, create_user_if_new, save_car, get_user_cars
from backend.listings import FRESH_FOR, ListingsUnavailable, find_similar, is_enabled, summarize
from backend.vin import VIN_PATTERN, fetch_vin, read_fuel, read_transmission
from training.train import clean_model_name

logger = logging.getLogger(__name__)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / 'models'
FRONTEND_DIR = BASE_DIR / 'frontend'

app = Flask(__name__, static_folder=str(FRONTEND_DIR), template_folder=str(FRONTEND_DIR))
CORS(app, supports_credentials=True, origins=["http://localhost:5173", "https://odomai.onrender.com"])

init_db()


@app.teardown_appcontext
def teardown_db(exception):
    close_db(exception)


model = joblib.load(MODELS_DIR / 'odomai_model.pkl')
target_encoder = joblib.load(MODELS_DIR / 'target_encoder.pkl')
model_columns = joblib.load(MODELS_DIR / 'model_columns.pkl')

TRAINING_REFERENCE_YEAR = 2026
MIN_YEAR = 1995
MAX_YEAR = 2026
MIN_ODOMETER = 1000
MAX_ODOMETER = 300000
MAX_ASKING_PRICE = 1000000
ALLOWED_FUEL_TYPES = {"gas", "diesel", "hybrid", "electric"}
ALLOWED_TRANSMISSIONS = {"automatic", "manual"}

MANUFACTURER_ALIASES = {
    'mercedes-benz': {'mercedes-benz', 'mercedes benz', 'mercedes'},
    'alfa-romeo': {'alfa-romeo', 'alfa romeo', 'alfa'},
    'range rover': {'range rover', 'range-rover', 'rangerover'},
    'land rover': {'land rover', 'land-rover', 'landrover'},
}


CONFIDENCE_BASE = 87.0
CONFIDENCE_PER_YEAR_OF_AGE = 1.7
CONFIDENCE_PER_10K_MILES = 0.15
CONFIDENCE_RARE_MODEL_PENALTY = 7.0
RARE_MODEL_MAX_LISTINGS = 120        
CONFIDENCE_AGE_RANGE = (5, 30)       
CONFIDENCE_PER_YEAR_BELOW_DATA = 6.0
CONFIDENCE_LIMITS = (10, 90)         
CONFIDENCE_BOOST = 15               
CONFIDENCE_MAX = 95                  

try:
    df_clean = pd.read_csv(MODELS_DIR / 'vehicles_clean.csv')
    MFR_MODELS = (
        df_clean.groupby('manufacturer')['model']
        .unique()
        .apply(lambda arr: sorted(arr.tolist()))
        .to_dict()
    )
    MODEL_LISTING_COUNTS = df_clean['model'].value_counts().to_dict()
except FileNotFoundError:
    MFR_MODELS = {}
    MODEL_LISTING_COUNTS = {}
    logger.error("vehicles_clean.csv not found — /metadata will return empty options.")


def normalize_manufacturer_key(value):
    return re.sub(r"[\s_-]+", ' ', str(value).lower().strip())


def canonicalize_manufacturer(value):
    normalized = normalize_manufacturer_key(value)
    for canonical, aliases in MANUFACTURER_ALIASES.items():
        if normalized in aliases:
            return canonical
    return normalized


def get_or_create_user_id():
    user_id = request.cookies.get('user_id')
    is_new = False
    if not user_id:
        user_id = str(uuid.uuid4())
        is_new = True
    return user_id, is_new


def compute_confidence(year, odometer, model_name=None):
    """Confidence Rating (0-100): the base accuracy score for this car, plus CONFIDENCE_BOOST, capped at CONFIDENCE_MAX."""
    age = max(0, TRAINING_REFERENCE_YEAR - int(year))
    mileage = max(0.0, float(odometer))
    is_rare_model = MODEL_LISTING_COUNTS.get(str(model_name).lower().strip(), RARE_MODEL_MAX_LISTINGS) < RARE_MODEL_MAX_LISTINGS

    min_age, max_age = CONFIDENCE_AGE_RANGE
    score = (
        CONFIDENCE_BASE
        - CONFIDENCE_PER_YEAR_OF_AGE * min(max(age, min_age), max_age)
        - CONFIDENCE_PER_10K_MILES * (mileage / 10000.0)
        - (CONFIDENCE_RARE_MODEL_PENALTY if is_rare_model else 0.0)
        - CONFIDENCE_PER_YEAR_BELOW_DATA * max(0, min_age - age)
    )
    low, high = CONFIDENCE_LIMITS
    base_score = int(max(low, min(high, round(score))))
    return min(CONFIDENCE_MAX, base_score + CONFIDENCE_BOOST)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})


@app.route('/metadata', methods=['GET'])
def metadata():
    return jsonify({
        "manufacturers": sorted(MFR_MODELS.keys()),
        "models_by_manufacturer": MFR_MODELS,
        "fuel_types": ["gas", "diesel", "hybrid", "electric"],
        "transmissions": ["automatic", "manual"],
        "live_listings": is_enabled()
    })


def match_model(manufacturer, model, trim):
    """The catalog's name for a car, or None if OdomAI does not support it."""
    # Some catalog entries include the trim, such as "1500 slt".
    for name in (model, f'{model} {trim}'):
        cleaned = clean_model_name(name.lower().strip())
        if cleaned in MFR_MODELS.get(manufacturer, []):
            return cleaned
    return None


@app.route('/vin/<vin>', methods=['GET'])
def look_up_vin(vin):
    vin = vin.strip().upper()
    if not VIN_PATTERN.fullmatch(vin):
        return jsonify({"error": "A VIN has 17 letters and numbers, and never uses I, O or Q"}), 400

    try:
        record = fetch_vin(vin)
    except (OSError, HTTPException, ValueError) as e:
        logger.warning("NHTSA VIN lookup failed: %s", type(e).__name__)
        return jsonify({"error": "VIN lookup is unavailable right now. You can still enter the car's details yourself."}), 502

    make, model, year = (record.get(key) or '' for key in ('Make', 'Model', 'ModelYear'))
    if not (make and model and year.isdigit()):
        return jsonify({"error": "No car found for that VIN. Check it for typos, or enter the details yourself."}), 404

    manufacturer = canonicalize_manufacturer(make)
    return jsonify({
        "description": f"{year} {make} {model}",
        "manufacturer": manufacturer if manufacturer in MFR_MODELS else None,
        "model": match_model(manufacturer, model, record.get('Trim') or ''),
        "year": int(year),
        "fuel": read_fuel(record),
        "transmission": read_transmission(record),
        # NHTSA error 1: the VIN's built-in check digit is wrong, which usually means a typo.
        "possible_typo": '1' in re.split(r'[,\s]+', record.get('ErrorCode') or '')
    })


@app.route('/similar', methods=['GET'])
def similar_cars():
    if not is_enabled():
        return jsonify({"enabled": False})

    manufacturer = canonicalize_manufacturer(request.args.get('manufacturer', ''))
    model_name = request.args.get('model', '').lower().strip()
    year = request.args.get('year', type=int)
    odometer = request.args.get('odometer', type=int)
    if model_name not in MFR_MODELS.get(manufacturer, []):
        return jsonify({"error": "Unknown manufacturer or model"}), 400
    if year is None or not MIN_YEAR <= year <= MAX_YEAR:
        return jsonify({"error": f"year must be between {MIN_YEAR} and {MAX_YEAR}"}), 400
    if odometer is None or not MIN_ODOMETER <= odometer <= MAX_ODOMETER:
        return jsonify({"error": f"odometer must be between {MIN_ODOMETER:,} and {MAX_ODOMETER:,}"}), 400

    try:
        listings, fetched_at = find_similar(manufacturer, model_name, year, odometer)
    except ListingsUnavailable:
        return jsonify({"error": "Live listings are unavailable right now. Your estimate isn't affected."}), 502

    return jsonify({
        "enabled": True,
        "fetched_at": fetched_at.isoformat(),
        "outdated": datetime.now(timezone.utc) - fetched_at >= FRESH_FOR,
        **summarize(listings, odometer)
    })


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    required_fields = ['manufacturer', 'model', 'fuel', 'transmission', 'year', 'odometer']
    missing = [f for f in required_fields if f not in data or data[f] in (None, '')]
    if missing:
        return jsonify({"error": f"Missing required field(s): {', '.join(missing)}"}), 400

    try:
        year_raw = float(data['year'])
        odometer = float(data['odometer'])
    except (ValueError, TypeError):
        return jsonify({"error": "year must be an integer and odometer must be a number"}), 400

    if not year_raw.is_integer():
        return jsonify({"error": f"year must be an integer between {MIN_YEAR} and {MAX_YEAR}"}), 400

    year = int(year_raw)
    if year < MIN_YEAR or year > MAX_YEAR:
        return jsonify({"error": f"year must be between {MIN_YEAR} and {MAX_YEAR}"}), 400

    if odometer < MIN_ODOMETER or odometer > MAX_ODOMETER:
        return jsonify({"error": f"odometer must be between {MIN_ODOMETER:,} and {MAX_ODOMETER:,}"}), 400

    asking_price = data.get('asking_price')
    if asking_price is not None:
        try:
            asking_price = float(asking_price)
        except (ValueError, TypeError):
            return jsonify({"error": "asking_price must be a number"}), 400
        if not 0 < asking_price <= MAX_ASKING_PRICE:
            return jsonify({"error": f"asking_price must be more than 0 and at most {MAX_ASKING_PRICE:,}"}), 400

    manufacturer = canonicalize_manufacturer(data['manufacturer'])
    model_name = str(data['model']).lower().strip()
    fuel = str(data['fuel']).lower().strip()
    transmission = str(data['transmission']).lower().strip()

    if fuel not in ALLOWED_FUEL_TYPES:
        return jsonify({"error": f"fuel must be one of: {', '.join(sorted(ALLOWED_FUEL_TYPES))}"}), 400

    if transmission not in ALLOWED_TRANSMISSIONS:
        return jsonify({"error": f"transmission must be one of: {', '.join(sorted(ALLOWED_TRANSMISSIONS))}"}), 400

    if MFR_MODELS:
        if manufacturer not in MFR_MODELS:
            return jsonify({"error": f"Unknown manufacturer: '{manufacturer}'"}), 400
        if model_name not in MFR_MODELS[manufacturer]:
            return jsonify({
                "error": f"Unknown model '{model_name}' for manufacturer '{manufacturer}'"
            }), 400

    age = max(0, TRAINING_REFERENCE_YEAR - year)
    miles_per_year = odometer / (age + 1.0)

    input_dict = {
        'manufacturer': manufacturer,
        'model': model_name,
        'fuel': fuel,
        'transmission': transmission,
        'age': age,
        'odometer': odometer,
        'miles_per_year': miles_per_year
    }
    input_df = pd.DataFrame([input_dict])

    try:
        encoded = target_encoder.transform(input_df)
        encoded = encoded[model_columns]
        log_pred = model.predict(encoded)
        predicted_price = float(np.expm1(log_pred)[0])
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    confidence = compute_confidence(year, odometer, model_name)
    rounded_price = round(predicted_price, 2)

    user_id, is_new_user = get_or_create_user_id()

    try:
        create_user_if_new(user_id)
        save_car(
            user_id=user_id,
            make=manufacturer,
            model=model_name,
            year=year,
            mileage=int(odometer),
            condition=None,
            predicted_price=rounded_price,
            confidence=confidence
        )
    except Exception as e:
        print(f"WARNING: Failed to save car history: {e}")

    response = jsonify({
        "predicted_price": rounded_price,
        "confidence": confidence,
        "asking_price_difference": None if asking_price is None else round(asking_price - rounded_price, 2),
        "input": {
            "manufacturer": manufacturer,
            "model": model_name,
            "fuel": fuel,
            "transmission": transmission,
            "year": year,
            "odometer": odometer
        }
    })

    if is_new_user:
        response.set_cookie(
            'user_id',
            user_id,
            max_age=60 * 60 * 24 * 365,
            secure=True,
            httponly=True,
            samesite='None'
        )

    return response


@app.route('/cars', methods=['GET'])
def get_cars():
    user_id = request.cookies.get('user_id')
    if not user_id:
        return jsonify([])

    try:
        cars = [dict(c) for c in get_user_cars(user_id)]
        # Always recompute with the current formula so history matches what /predict shows,
        # including rows saved before the formula changed or before confidence was stored.
        for car in cars:
            car['confidence'] = compute_confidence(car['year'], car['mileage'], car['model'])
        return jsonify(cars)
    except Exception as e:
        return jsonify({"error": f"Failed to retrieve cars: {str(e)}"}), 500


@app.route('/', methods=['GET'])
def index():
    return app.send_static_file('index.html')


if __name__ == '__main__':
    app.run(debug=True)
