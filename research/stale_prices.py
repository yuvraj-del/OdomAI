"""How out of date is the 2021 price model, and how much recent data fixes it?

    pip install pyarrow
    python -m research.stale_prices path/to/usa_used_cars_carscom_1_6m.parquet

Prints every table in research/README.md. The dataset is not in this repo; the report says where it comes from.
"""
import sys

import joblib
import numpy as np
import pandas as pd

from training.train import CLEAN_CSV, MODELS_DIR, REFERENCE_YEAR, build_features, clean_model_name, fit, predict

SAMPLE_SIZES = [300, 1000, 3000, 10000]
SEEDS = range(5)
OLD_LISTING_YEAR = 2021
COLUMNS = ['vin', 'make', 'model', 'year', 'price_usd', 'mileage_miles', 'fuel', 'transmission',
           'stock_type', 'seller_id', 'seller_name']
RARITY_BINS = [-1, 0, 2, 9, 29, np.inf]
RARITY_LABELS = ['0', '1-2', '3-9', '10-29', '30+']


def load_recent(path, catalog):
    df = pd.read_parquet(path, columns=COLUMNS).rename(
        columns={'make': 'manufacturer', 'price_usd': 'price', 'mileage_miles': 'odometer'})
    df = df[(df['stock_type'] != 'New') & (df['seller_id'].fillna('') != '')
            & ~df['seller_name'].fillna('').str.lower().str.contains('private')].drop_duplicates('vin')
    df = df[df['price'].between(1000, 120000) & df['odometer'].between(1000, 300000) & df['year'].between(1995, 2026)]

    fuel = df['fuel'].fillna('').str.lower()
    df['fuel'] = np.select(
        [fuel.str.contains('hybrid|gas/electric'), fuel.str.contains('diesel'),
         fuel.str.contains('gas|petrol|unleaded|flex'), fuel == 'electric'],
        ['hybrid', 'diesel', 'gas', 'electric'], '')
    # About half the source has no transmission; those are treated as automatic.
    gearbox = df['transmission'].fillna('').str.lower()
    df['transmission'] = np.where(gearbox.str.contains('manual') & ~gearbox.str.contains('auto'), 'manual', 'automatic')
    df['manufacturer'] = df['manufacturer'].str.lower().str.strip().replace('alfa romeo', 'alfa-romeo')
    names = df['model'].fillna('').str.lower().str.strip()
    df['model'] = names.map({name: clean_model_name(name) for name in names.unique()})

    supported = set(zip(catalog['manufacturer'], catalog['model']))
    df = df[df['fuel'] != '']
    return df[[pair in supported for pair in zip(df['manufacturer'], df['model'])]].reset_index(drop=True)


def split_by_dealer(df, seed):
    """Hold out whole dealerships, so no dealer's pricing habits appear in both training and test."""
    dealers = np.array(sorted(df['seller_id'].unique()))
    held_out = np.random.default_rng(seed).choice(dealers, len(dealers) // 5, replace=False)
    is_test = df['seller_id'].isin(held_out)
    assert not set(df[is_test]['seller_id']) & set(df[~is_test]['seller_id'])
    return df[~is_test], df[is_test]


def summary(price, predicted):
    error = (predicted - price).abs() / price
    return {'MAE': (predicted - price).abs().mean(), 'miss': error.median(),
            'within 20%': (error <= 0.2).mean(), 'lean': (predicted / price - 1).median()}


def show(title, rows):
    table = pd.DataFrame(rows)
    for col in table.columns.intersection(['MAE', 'app MAE', 'new only MAE', 'old + new MAE']):
        table[col] = table[col].map('${:,.0f}'.format)
    for col in table.columns:
        if table[col].dtype == float:
            table[col] = table[col].map('{:.1%}'.format)
    print(f'\n## {title}\n{table.to_string(index=False)}', flush=True)


def model_bootstrap(rows, repeats=1000):
    """95% interval for the change in average % error, resampling car models so a few common ones cannot decide the result."""
    totals = rows.assign(change=rows['old + new'] - rows['new only']).groupby('model')['change'].agg(['sum', 'count']).to_numpy()
    picks = np.random.default_rng(0).integers(0, len(totals), (repeats, len(totals)))
    sums = totals[picks].sum(axis=1)
    return np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])


def main(path):
    old = pd.read_csv(CLEAN_CSV)
    recent = load_recent(path, old)
    features = build_features(recent)
    recent['app'] = predict(joblib.load(MODELS_DIR / 'target_encoder.pkl'), joblib.load(MODELS_DIR / 'odomai_model.pkl'), features)
    # Shifting the year gives each 2021 listing its age when it was listed.
    old_model = fit(build_features(old.assign(year=old['year'] + REFERENCE_YEAR - OLD_LISTING_YEAR)), old['price'])
    recent['ages fixed'] = predict(*old_model, features)
    with_old = features.assign(old_log_price=np.log1p(recent['ages fixed']))

    print(f"{len(recent):,} supported used cars, {recent['seller_id'].nunique():,} dealers")

    # Neither of these models has seen any recent listing, so every one can be used to score them.
    price = recent['price']
    segments = {'All': price > 0, '2022 or older': recent['year'] <= 2022, '2023 or newer': recent['year'] > 2022,
                'Under $10k': price < 10000, 'Over $40k': price > 40000}
    show('Current app on recent listings', [
        {'cars': name, 'count': int(mask.sum()), 'model': col, **summary(price[mask], recent[col][mask])}
        for name, mask in segments.items() for col in ['app', 'ages fixed']])

    curve, per_car = [], []
    for seed in SEEDS:
        # Each repeat holds out different dealers and draws a different sample.
        train, test = split_by_dealer(recent, seed)
        price = test['price']
        for size in SAMPLE_SIZES + ([len(train)] if seed == 0 else []):
            sample = np.random.default_rng(seed).choice(train.index, size, replace=False)
            seen = test['model'].map(recent['model'][sample].value_counts()).fillna(0)
            cars = pd.DataFrame({'size': size, 'seed': seed, 'model': test['model'],
                                 'examples': pd.cut(seen, RARITY_BINS, labels=RARITY_LABELS),
                                 'app': (test['app'] - price).abs() / price,
                                 'ages fixed': (test['ages fixed'] - price).abs() / price})
            for name, columns in {'new only': features, 'old + new': with_old}.items():
                predicted = pd.Series(predict(*fit(columns.loc[sample], recent['price'][sample]), columns.loc[test.index]), test.index)
                curve.append({'recent listings': size, 'model': name, **summary(price, predicted)})
                cars[name] = (predicted - price).abs() / price
            per_car.append(cars)
    curve = pd.DataFrame(curve).groupby(['recent listings', 'model'], as_index=False).mean()
    show('Accuracy by amount of recent data', curve)

    per_car = pd.concat(per_car)
    rare = []
    for size in SAMPLE_SIZES:
        for label in RARITY_LABELS:
            rows = per_car[(per_car['size'] == size) & (per_car['examples'] == label)]
            if rows.empty:
                continue
            low, high = model_bootstrap(rows)
            runs = (rows['old + new'] - rows['new only']).groupby(rows['seed']).mean()
            rare.append({'recent listings': f'{size:,}', 'examples of model': label, 'models': rows['model'].nunique(),
                         'cars per run': int(len(rows) / len(SEEDS)),
                         **{f'{name} miss': rows[name].median() for name in ['app', 'ages fixed', 'new only', 'old + new']},
                         'mean change': (rows['old + new'] - rows['new only']).mean(), 'low': low, 'high': high,
                         'best run': runs.min(), 'worst run': runs.max()})
    show('Rare cars: does the old model help?', rare)


if __name__ == '__main__':
    main(sys.argv[1])
