"""Train and evaluate the OdomAI price model.

    python -m training.train                       evaluate only, writes nothing
    python -m training.train --raw vehicles.csv    rebuild the clean data from the Kaggle file first
    add --save                                     replace the files in models/ that the app loads
"""
import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from category_encoders import TargetEncoder
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from xgboost import XGBRegressor

MODELS_DIR = Path(__file__).resolve().parent.parent / 'models'
CLEAN_CSV = MODELS_DIR / 'vehicles_clean.csv'

SEED = 42
# Fixed, not today's year, so reruns match. Must equal TRAINING_REFERENCE_YEAR in backend/app.py (tested).
REFERENCE_YEAR = 2026
COLUMNS = ['price', 'year', 'manufacturer', 'model', 'fuel', 'odometer', 'transmission']
CATEGORICAL = ['manufacturer', 'model', 'fuel', 'transmission']
# Column order matters: the saved model expects it.
FEATURES = ['manufacturer', 'model', 'fuel', 'odometer', 'transmission', 'age', 'miles_per_year']
MIN_LISTINGS_PER_MODEL = 30
MAX_ROWS = 100_000

# Listings filed under the wrong make, corrected from the model name.
ICONIC_MODEL_TO_MAKE = {
    r'\bprius\b': 'toyota',
    r'\baltima\b': 'nissan',
    r'\bcivic\b': 'honda',
    r'\bcorolla\b': 'toyota',
    r'\bcamry\b': 'toyota',
    r'\baccord\b': 'honda',
    r'\bmustang\b': 'ford',
    r'\bwrangler\b': 'jeep',
    r'\bsanta fe\b': 'hyundai',
    r'\bc-?class\b|\bc300\b|\bc250\b': 'mercedes-benz',
    r'\bsorento\b': 'kia',
    r'\bgrand caravan\b|\bcaravan\b': 'dodge',
    r'\bsilverado\b': 'chevrolet',
    r'\bf-?150\b|\bf150\b': 'ford',
}

# Applied in order: later patterns rely on earlier ones.
MODEL_NAME_RULES = [
    (r'^(benz|romeo|scion|subaru|mazda|ford|chevy|chevrolet)\s+', ''),
    (r'[\&\+]', ' and '),
    (r'\bex l\b|\bexl\b', 'ex-l'),
    (r'\blx l\b|\blxl\b', 'lx-l'),
    (r'\btrd off road\b', 'trd off-road'),
    (r'\bprius plug in\b|\bprius plug-in\b', 'prius prime'),
    (r'\b2\.5s\b|\b2\.5 s\b', '2.5s'),
    (r'\bwrangler unlimi.*\b|\bwrangler jk\b', 'wrangler unlimited'),
    (r'\bf 150\b|\bf150\b', 'f-150'),
    (r'\bf 250\b|\bf250\b', 'f-250'),
    (r'\bf 350\b|\bf350\b', 'f-350'),
    (r'\b(rav|4runner|rx|es|is|gs|gx|lx|nx|e|f|f-)\s*(\d+)\b', r'\1\2'),
    (r'\b(4d|4dr|2d|2dr|sedan|coupe|hatchback|wagon|suv|truck|pickup|clean|title|gas|diesel|hybrid|electric'
     r'|sport utility|cargo van|cargo|passenger)\b', ''),
    (r'\b(4x4|awd|4wd|fwd|rwd|2wd)\b', ''),
    (r'[\s\-]+', ' '),
]

# Wrong make/model pairs the rules above do not catch.
LEAK_DROPS = {
    'chevrolet': ['e350', 'gladiator', 'savana 2500', 'grand prix', 'envoy', 'srx'],
    'gmc': ['e350', 'suburban', 'suburban 1500', 'suburban 2500', 'tahoe'],
    'dodge': ['sebring'],
    'kia': ['versa'],
    'lincoln': ['mountaineer'],
    'ram': ['titan'],
    'saturn': ['solstice'],
    'toyota': ['pilot ex l'],
    'mazda': ['m3'],
}
GENERIC_MODELS = ['van', 'sport', '3', '5', '6', '1500', '2500', '3500', '5500', '2500hd']


def fix_manufacturer(manufacturer, model):
    for pattern, make in ICONIC_MODEL_TO_MAKE.items():
        if re.search(pattern, model):
            return make
    return manufacturer


def clean_model_name(model):
    if not model or model == 'nan':
        return 'other'
    cleaned = model
    for pattern, replacement in MODEL_NAME_RULES:
        cleaned = re.sub(pattern, replacement, cleaned)
    return cleaned.strip() or model


def clean(raw):
    df = raw[COLUMNS].dropna()
    df = df[df['price'].between(1000, 120000) & df['odometer'].between(1000, 300000) & df['year'].between(1995, 2024)].copy()
    for col in CATEGORICAL:
        df[col] = df[col].astype(str).str.lower().str.strip()

    df = df[df['manufacturer'] != 'harley-davidson']
    df['manufacturer'] = df['manufacturer'].replace('rover', 'land rover')
    df['manufacturer'] = [fix_manufacturer(make, model) for make, model in zip(df['manufacturer'], df['model'])]
    df['model'] = df['model'].map({name: clean_model_name(name) for name in df['model'].unique()})

    for make, models in LEAK_DROPS.items():
        df = df[~((df['manufacturer'] == make) & df['model'].isin(models))]
    df = df[~df['model'].isin(GENERIC_MODELS)].drop_duplicates()
    counts = df['model'].value_counts()
    df = df[df['model'].isin(counts[counts >= MIN_LISTINGS_PER_MODEL].index)]
    return df.sample(n=min(MAX_ROWS, len(df)), random_state=SEED)


def build_features(df):
    age = (REFERENCE_YEAR - df['year']).clip(lower=0)
    return df.assign(age=age, miles_per_year=df['odometer'] / (age + 1.0))[FEATURES]


def fit(X, price):
    # Log price makes the model minimize percentage error rather than dollar error.
    log_price = np.log1p(price)
    encoder = TargetEncoder(cols=CATEGORICAL, smoothing=10)
    encoded = encoder.fit_transform(X, log_price)
    # n_jobs=1: XGBoost row sampling depends on the thread count, so more threads give a different model per machine.
    model = XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, random_state=SEED, n_jobs=1)
    return encoder, model.fit(encoded, log_price)


def predict(encoder, model, X):
    return np.expm1(model.predict(encoder.transform(X)))


def mae(actual, predicted):
    return float(np.mean(np.abs(actual - predicted)))


def report(df, X_train, X_test, y_train, y_test, predicted):
    error = (predicted - y_test).abs() / y_test
    baseline = X_test['model'].map(y_train.groupby(X_train['model']).median()).fillna(y_train.median())
    model_mae, baseline_mae = mae(y_test, predicted), mae(y_test, baseline)
    print(f'\nHeld-out listings: {len(y_test):,}')
    print(f'MAE ${model_mae:,.0f} | median error {error.median():.1%} | R2 {r2_score(y_test, predicted):.3f}')
    print(f'Baseline (median price per model) MAE ${baseline_mae:,.0f}, so {1 - model_mae / baseline_mae:.0%} lower error')

    listings = X_test['model'].map(df['model'].value_counts())
    segments = {
        '8 years old or newer': X_test['age'] <= 8,
        '$20k-$40k': y_test.between(20000, 40000),
        '$10k-$20k': y_test.between(10000, 20000),
        'Models under 120 listings': listings < 120,
        'Over 20 years old': X_test['age'] > 20,
        'Under $5k': y_test < 5000,
    }
    print(f"\n{'Segment':28}{'Count':>8}{'Within 20%':>12}{'Median error':>14}")
    for name, mask in segments.items():
        print(f'{name:28}{mask.sum():>8,}{(error[mask] <= 0.2).mean():>12.0%}{error[mask].median():>14.1%}')


def cross_validate(X, y):
    maes, r2s = [], []
    for train, test in KFold(n_splits=5, shuffle=True, random_state=SEED).split(X):
        # The encoder is refit in every fold, so no test price reaches the features.
        predicted = predict(*fit(X.iloc[train], y.iloc[train]), X.iloc[test])
        maes.append(mae(y.iloc[test], predicted))
        r2s.append(r2_score(y.iloc[test], predicted))
    print(f'\n5-fold CV: MAE ${np.mean(maes):,.0f} +/- {np.std(maes):,.0f}, R2 {np.mean(r2s):.3f} +/- {np.std(r2s):.3f}')


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate the OdomAI price model.')
    parser.add_argument('--raw', type=Path, help='Kaggle vehicles.csv; rebuilds the clean data instead of using models/vehicles_clean.csv')
    parser.add_argument('--save', action='store_true', help='replace the files in models/ that the app loads')
    args = parser.parse_args()

    df = clean(pd.read_csv(args.raw, usecols=COLUMNS)) if args.raw else pd.read_csv(CLEAN_CSV)
    print(f"{len(df):,} listings, {df['manufacturer'].nunique()} manufacturers, {df['model'].nunique()} models")

    X, y = build_features(df), df['price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    encoder, model = fit(X_train, y_train)
    report(df, X_train, X_test, y_train, y_test, predict(encoder, model, X_test))
    cross_validate(X, y)

    if args.save:
        if args.raw:
            df.to_csv(CLEAN_CSV, index=False)
        joblib.dump(model, MODELS_DIR / 'odomai_model.pkl')
        model.save_model(MODELS_DIR / 'odomai_model.json')
        joblib.dump(encoder, MODELS_DIR / 'target_encoder.pkl')
        joblib.dump(FEATURES, MODELS_DIR / 'model_columns.pkl')
        print(f'\nSaved to {MODELS_DIR}')


if __name__ == '__main__':
    main()
