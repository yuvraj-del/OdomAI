# OdomAI

[![Tests](https://github.com/yuvraj-del/OdomAI/actions/workflows/tests.yml/badge.svg)](https://github.com/yuvraj-del/OdomAI/actions/workflows/tests.yml)

**Tells anyone buying or selling a used car what it is worth, from six details.** [Try it live](https://odomai.onrender.com) (free hosting, so the first visit can take about a minute to wake up).

![OdomAI pricing a 2015 Toyota Camry](docs/demo.gif)

**54% lower error than guessing each model's median price** ($2,949 vs. $6,432 mean absolute error on 20,000 held-out listings).

## How it works

1. **Clean:** pandas and a regex pipeline turn messy Craigslist ads into 100,000 listings across 830 models.
2. **Train:** XGBoost learns log-price from make, model, age, mileage, fuel and transmission. The data is split before target encoding, so no test prices leak into the features.
3. **Serve:** a Flask API fills in the car from its VIN (using NHTSA's free service), validates the input and runs the model.
4. **Show:** a React page displays the price, a rule-based confidence score, and how the seller's asking price compares. PostgreSQL keeps each visitor's history.
5. **Compare:** similar cars for sale today, from [Auto.dev](https://auto.dev), appear next to the estimate and the asking price.

**Prices are out of date.** The model learned from 2021 listings. On 528,884 cars listed in October 2026, its typical miss is 25%. Retraining on 10,000 recent listings cut that to 10% in testing, but that model is not deployed. [Read the study](research/README.md).

**Stack:** Python, pandas, scikit-learn, XGBoost, Flask, PostgreSQL, React

## Run it locally

Requires Python 3.12.

```bash
git clone https://github.com/yuvraj-del/OdomAI.git
cd OdomAI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r config/requirements.txt
python -m backend.app
```

Open **http://localhost:5000**. Predictions work right away.

To enable saved history, create a `.env` file in the project root with a PostgreSQL connection string:

```text
DATABASE_URL=postgresql://user:password@localhost:5432/odomai
```

To show similar cars for sale, add a free [Auto.dev](https://www.auto.dev/pricing) API key as `AUTODEV_API_KEY`. Without it, the rest of the app works and that section stays hidden.


Run the tests with `python -m unittest discover -s tests -v`.

---

# Details

## Results at a glance

Accuracy figures are for 20,000 held-out listings from 2021, not today's prices. The app shows the model's estimate directly, with no adjustment on top.

| | |
|---|---|
| **Training data** | 100,000 cleaned listings, 36 manufacturers, 830 distinct models, model years 1995-2022 |
| **Typical error** | **$2,949** mean absolute error, **16%** median error on 20,000 held-out listings |
| **Explained variance** | **R² = 0.82** |
| **vs. a naive baseline** | Predicting each model's median price gives $6,432 MAE, so the model **cuts the error by 54%** |
| **Stability** | 5-fold cross-validation, target encoder refit inside each fold: MAE **$2,942 ± 20**, R² 0.822 ± 0.004 |
| **Tests** | 44 unit tests covering data cleaning, brand aliases, VIN lookup, live listings and their backups, the prediction endpoint and the confidence score |

---

## What I built

| Layer | What I did | Tools |
|---|---|---|
| **Data** | Turned messy classified ads into a clean modelling table: filtered impossible prices, mileage and years, normalized text, fixed listings filed under the wrong make, and collapsed hundreds of spelling variants of model names with a regex pipeline | pandas, NumPy, regex |
| **Model** | Engineered features, split the data *before* encoding to prevent leakage, target-encoded 830 models, trained on log-price, and evaluated against a baseline with cross-validation | scikit-learn, category_encoders, XGBoost |
| **API** | Designed a small REST API with strict input validation, brand-alias handling, and a confidence score alongside each prediction | Flask, joblib |
| **Database** | Designed the schema, wrote an idempotent migration, and stored anonymous per-visitor history | PostgreSQL, psycopg2 |
| **Front end** | Built a responsive single-page app with live validation, an SVG confidence gauge, and a history view | React 18 |

```mermaid
flowchart LR
    subgraph Offline["Offline: data to model"]
        A["Raw listings"] --> B["pandas: clean and<br/>engineer features"]
        B --> C["Target encoding +<br/>XGBoost on log-price"]
        C --> D[("Saved model<br/>artifacts")]
    end

    subgraph Online["Online: request to prediction"]
        U["React UI"] -- "POST /predict" --> F["Flask API"]
        F --> V["Validate and<br/>normalize input"]
        V --> M["Model estimate"]
        M --> R["Price +<br/>confidence score"]
        R --> U
        R --> P[("PostgreSQL<br/>history")]
        U -- "GET /cars" --> P
    end

    D -. "loaded at startup" .-> M
```

---

## The model

### Data
The training data comes from the public Kaggle [Used Cars Dataset](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data) (Craigslist Cars & Trucks data), listed under CC0: Public Domain. `models/vehicles_clean.csv` is a cleaned 100k-row, 7-column subset of it, included so the app can fill its dropdowns and count listings per model. Raw classified listings are noisy, so most of the accuracy is decided in the cleaning:

- Kept only listings with all seven needed fields, with prices of $1k-$120k, 1k-300k miles, and model years 1995 and later.
- Lower-cased and trimmed all text, and removed motorcycle listings (Harley-Davidson).
- Re-assigned iconic models (Camry, Civic, F-150, Wrangler, ...) that were filed under the wrong manufacturer.
- Standardized model names with an ordered regex pipeline, so variants like `f150`, `f 150` and `F-150 4x4` collapse into one model, and body-style and drivetrain words are stripped.
- Removed duplicates and models with fewer than 30 listings, so every model has enough examples for stable statistics, then sampled 100k rows with a fixed seed.

### Features and design choices

| Choice | Why |
|---|---|
| `age` and `miles_per_year` | More comparable than a raw year. Separates a 5-year-old car with 60k miles (normal) from one with 150k (heavily used) |
| **Log-transformed target** | Prices are heavily right-skewed. Training on `log(1 + price)` makes the model minimize *percentage* error, so a miss on a $6k sedan counts as much as a proportional miss on a $30k truck |
| **Target encoding** | `model` has 830 values. One-hot encoding would add 830 sparse columns; target encoding gives one numeric column, with smoothing to pull rarely-seen models toward the global average |
| **Split before encoding** | The encoder is fitted on the training set only. Fitting it on all the data would leak test prices into the features |
| **XGBoost** | 400 trees, depth 6, learning rate 0.05, 80% row and column subsampling |

Age is the strongest signal (about 43% of the deployed model's feature importance), followed by model name (17%), mileage (17%) and fuel type (13%). Manufacturer contributes about 5%.

### How accurate is it, really?

Overall numbers are in the table at the top. Breaking the held-out results down shows where it is strong and where it is not:

| Segment (held-out listings) | Within ±20% | Median error |
|---|---|---|
| Cars 8 years old or newer | 69% | 12.7% |
| Cars priced $20k-$40k | 69% | 13.1% |
| Cars priced $10k-$20k | 63% | 15.0% |
| Models with fewer than 120 listings | 53% | 18.5% |
| Cars over 20 years old | 40% | 25.6% |
| Cars priced under $5k | 40% | 26.4% |

It is weakest at the extremes: very cheap cars, where a small dollar miss is a large percentage, and very old cars.

### Reproduce it

```bash
python -m training.train                                 # train and evaluate, writes nothing
python -m training.train --raw path/to/vehicles.csv      # rebuild the clean data from the Kaggle file first
```

Add `--save` to replace the files in `models/` that the app loads. Rebuilding from the Kaggle file gives exactly the committed `vehicles_clean.csv`.

The script reports $2,953 MAE against $2,949 for the deployed model. XGBoost's row sampling depends on the number of CPU threads, and the deployed model was trained before the script fixed that at one. Changing only the thread count moved MAE between about $2,946 and $2,967, so treat gains of that size as noise.

---

## The API

Flask serves both the API and the static front end.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Health check |
| `GET /metadata` | Supported manufacturers, models, fuel types and transmissions (drives the UI dropdowns) |
| `POST /predict` | Validate a car, return the price estimate and confidence, and save it to the visitor's history |
| `GET /vin/<vin>` | Look up a car by VIN and match it to the supported models |
| `GET /similar` | Used cars for sale now with a similar year and mileage, and their middle price |
| `GET /cars` | The visitor's saved predictions, newest first |

```bash
curl -X POST https://odomai.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"manufacturer": "toyota", "model": "camry", "fuel": "gas",
       "transmission": "automatic", "year": 2015, "odometer": 80000}'
```

```json
{
  "predicted_price": 12655.69,
  "confidence": 82,
  "asking_price_difference": null,
  "input": { "manufacturer": "toyota", "model": "camry", "fuel": "gas",
             "transmission": "automatic", "year": 2015, "odometer": 80000.0 }
}
```

**Engineering details**
- **VIN lookup**: calls NHTSA with an 8-second limit and keeps recent results in memory. If NHTSA is down, the form still works by hand. On 600 real VINs from 2022 or earlier, it matched about 80% to a supported model; most of the rest are cars OdomAI does not support.
- **Live similar cars**: loaded alongside the estimate, so a slow listings service never delays the price. Results are saved in PostgreSQL and reused for a day, which protects the free plan's 1,000 calls a month. A timeout or server error is retried once. If Auto.dev still fails, the app shows the last saved result (up to 14 days old) with its date, and waits a minute before trying again.
- **Asking-price check**: send an optional `asking_price` to get `asking_price_difference` (asking price minus estimate). The page shows the gap next to the model's typical 25% miss instead of calling a price fair or unfair.
- **Strict validation** with clear 400 errors: required fields, integer year, mileage range, allowed fuel types and transmissions, and known manufacturer/model pairs. Inputs are limited to what the model can reasonably handle.
- **Manufacturer aliasing**: `Mercedes Benz`, `mercedes-benz` and `mercedes` all resolve to the same brand.
- **Graceful degradation**: if the database is unavailable, the prediction is still returned and only the history save is skipped.

---

## The database

PostgreSQL stores each anonymous visitor's history. Identity is a random ID in an `HttpOnly`, `Secure`, `SameSite=None` cookie, so no sign-up is needed.

```sql
CREATE TABLE users (
    id TEXT PRIMARY KEY
);

CREATE TABLE cars (
    id              TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL REFERENCES users(id),
    make            TEXT NOT NULL,
    model           TEXT NOT NULL,
    year            INTEGER NOT NULL,
    mileage         INTEGER NOT NULL,
    condition       TEXT,
    predicted_price REAL NOT NULL,
    confidence      INTEGER,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

- Tables are created on startup with `CREATE TABLE IF NOT EXISTS`, and later schema changes ship as idempotent `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` migrations, so redeploys are safe.
- The history view recomputes confidence with the current formula, so a saved car never disagrees with what the prediction page showed.
- If `DATABASE_URL` is not set, the app still runs and predicts; only history is disabled.

---

## The front end

A responsive React 18 single-page app (loaded from a CDN, no build step):

- Dependent dropdowns (models filter by manufacturer), populated from the API.
- Live inline validation of year and mileage, and a submit button that only enables when the form is valid (the server validates again).
- An instrument-panel look: a mechanical odometer in the header shows the miles as you type, the price rolls into place on the same drums, and the SVG **confidence gauge** needle sweeps up. All of it is plain CSS, and it is switched off for visitors who ask for reduced motion.
- Similar cars for sale as photo cards, with every price plotted on one line next to the estimate and the asking price.
- A **My Cars** history tab with saved date, price and confidence.
- Layout adapts to phones.

---

## Testing

```bash
python -m unittest discover -s tests -v
```

The suite covers the data-cleaning rules, that training and the app build features the same way, brand-alias normalization, VIN matching and what happens when NHTSA fails, live listings (saved results, retries, fallbacks and malformed replies), the asking-price check, that `/predict` returns the model's estimate unadjusted, and the confidence score's behavior: it falls with age and mileage, is lower for cars newer than the data and for rare models, and always stays within its limits.

---

## Project structure

```text
OdomAI/
├── backend/
│   ├── app.py            # Flask API: validation, model inference, confidence
│   ├── db.py             # PostgreSQL schema, migrations and queries
│   ├── listings.py       # similar cars for sale, from Auto.dev
│   └── vin.py            # NHTSA VIN lookup
├── frontend/
│   └── index.html        # React single-page app
├── models/
│   ├── odomai_model.pkl      # trained XGBoost model
│   ├── odomai_model.json     # same model in XGBoost's portable format
│   ├── target_encoder.pkl    # fitted target encoder
│   ├── model_columns.pkl     # feature order the model expects
│   └── vehicles_clean.csv    # cleaned dataset (catalog for dropdowns and model counts)
├── tests/
│   ├── test_app_logic.py
│   ├── test_listings.py
│   ├── test_training.py
│   └── test_vin.py
├── research/
│   ├── README.md         # study: how out of date the model is, and what fixes it
│   └── stale_prices.py   # reproduces the study
├── training/
│   └── train.py          # data cleaning, training and evaluation
└── config/
    ├── requirements.txt
    └── runtime.txt
```
