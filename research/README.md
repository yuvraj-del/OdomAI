# How out of date is a used-car price model, and how little new data fixes it?

## Summary

OdomAI's model learned from Craigslist listings posted between April 4 and May 5, 2021. I scored it on 528,884 used cars listed in October 2026.

- **The app is far off today's prices.** Its typical miss is 25%, against 16% on held-out 2021 listings.
- **A little recent data fixes most of it.** Retraining on 10,000 recent listings cuts the typical miss to 10%. Using all 423,132 available for training only reaches 9%.
- **The old model is still worth keeping for rare cars.** For cars with no examples in the recent sample, combining old and new cuts the typical miss from 28% to 22% (with 10,000 recent listings). For common cars it makes no practical difference.

"Typical miss" is the median percentage error. "Lean" is the median signed error, so -10% means prices are usually 10% too low.

## Question and prediction

Can a valuation model be made accurate again with limited recent data, particularly for cars that have few recent listings?

I expected the 2021 model to help most on rare cars, because it has seen examples of them that a small recent sample has not.

## Data

| | Old | Recent |
|---|---|---|
| Source | [Craigslist listings (Kaggle)](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data) | [Cars.com listings by AutoMarketAPI (Hugging Face)](https://huggingface.co/datasets/KTHESAT/usa-used-car-market-cars-com), labeled CC BY 4.0 |
| Posted or collected | April 4 to May 5, 2021 | October 17, 2026 |
| Rows used | 100,000 | 528,884 used cars from 16,378 dealers |

The recent data goes through the same price, mileage and model-name cleaning as the old data. Only cars the app supports are included.

## Method

- **Held-out dealers.** For the retrained models, one in five dealerships is kept entirely out of training, so a model cannot score well by learning one dealer's pricing. The first two models below never saw any recent listing, so they are scored on all of them.
- **Models compared**
  - *App*: the deployed model.
  - *Ages fixed*: the 2021 data retrained with each car's age when it was listed. The app counts age as of 2026, so it prices a 2020 car as it was priced in 2021.
  - *New only*: the same type of model trained only on recent listings.
  - *Old + new*: trained on recent listings, with the *ages fixed* estimate as an extra input.
- **Repeats.** Sample sizes up to 10,000 are averaged over five repeats, each with different held-out dealers and a different sample. The full-size row is a single run.

## Results

### 1. The current app on recent listings

| Cars | Count | App: typical miss | App: lean | Ages fixed: typical miss | Ages fixed: lean |
|---|---|---|---|---|---|
| All | 528,884 | 24.8% | -12% | 21.0% | -17% |
| 2022 or older | 248,539 | 23.0% | +12% | 24.1% | -18% |
| 2023 or newer | 280,345 | 25.8% | -25% | 18.8% | -17% |
| Under $10k | 62,671 | 32.8% | +30% | 22.9% | -11% |
| Over $40k | 109,415 | 31.2% | -31% | 27.4% | -27% |

Fixing the ages helps overall, but not for cars from 2022 or older, and it leaves prices about 17% too low.

### 2. How much recent data is needed

| Recent listings | New only: average error | New only: typical miss | Old + new: average error | Old + new: typical miss |
|---|---|---|---|---|
| 300 | $6,777 | 18.2% | $5,815 | 15.2% |
| 1,000 | $4,940 | 13.1% | $4,707 | 12.5% |
| 3,000 | $4,046 | 10.8% | $3,995 | 10.7% |
| 10,000 | $3,581 | 9.6% | $3,565 | 9.6% |
| 423,132 | $3,195 | 8.9% | $3,182 | 8.8% |

The app's average error across all recent cars is $8,155.

### 3. Rare cars

A car counts as rare by how many listings of its model were in the recent sample. This table uses 10,000 recent listings.

| Recent examples of the model | Cars per repeat | App | New only | Old + new | Change in average miss (95% interval) | Range over five repeats |
|---|---|---|---|---|---|---|
| 0 | 417 | 25.9% | 27.6% | **22.1%** | -9.8 points (-12.3 to -7.4) | -12.0 to -5.3 |
| 1-2 | 1,171 | 26.1% | 20.6% | **18.9%** | -2.5 points (-3.4 to -1.5) | -3.9 to -1.1 |
| 3-9 | 4,198 | 24.0% | 16.6% | **15.7%** | -1.1 points (-2.0 to -0.2) | -1.9 to -0.5 |
| 10-29 | 12,572 | 26.6% | 11.8% | 11.7% | -0.3 points (-0.7 to 0.1) | -1.0 to 0.2 |
| 30 or more | 86,363 | 24.5% | 9.0% | 9.0% | 0.0 points (-0.1 to 0.0) | -0.1 to 0.0 |

App, New only and Old + new show typical (median) misses. The change column compares *old + new* with *new only* on the average miss, which is more affected by large errors. Intervals resample whole car models, so a few common ones cannot decide the result.

The prediction held: the fewer recent examples, the more the old model helps. For models with two or fewer recent examples, it helped in all five repeats at every sample size (300, 1,000, 3,000 and 10,000). Even so, a 22% miss is not good. **The old model makes rare cars less wrong, not accurate.**

## What went wrong along the way

- **The usual test hid the problem.** On held-out 2021 listings, fixing the ages changed average error by only $7, because those test cars are from 2021 too.
- **A small check pointed the wrong way.** I first compared the models with 115 average prices covering six car models and rough mileage bands. It suggested that fixing the ages made prices worse. The larger test, with real mileages, showed a small improvement.

- **One dealer split was not enough.** My first rare-car result held out a single set of dealers and showed a 15-point gain for unseen models. A different set gave 8 points. The conclusion was the same, but the size was not, so every repeat now uses a different split.

## Limits

- **Seller type and time are mixed together.** The old data is Craigslist and the recent data is almost all dealers, who usually ask more. Part of the gap is not about age.
- **Asking prices, not sale prices.**
- **One day of recent data.** This shows how far off the model is now, not how quickly it got there.
- **Supported cars only.** Models that first appeared after 2021 are left out. So is the RAM 1500, because the cleaning rules drop any model named just "1500".
- **Missing details.** About half of the recent listings have no transmission and are treated as automatic. Trim is not used.
- **Usage rights.** The dataset's publisher is not affiliated with Cars.com, and I could not confirm Cars.com's terms. The data is not in this repo, and no model trained on it is deployed.

## Reproduce it

Download the parquet file from the Hugging Face page above, then run this from the project root. It takes about a minute and prints the three result tables (the rare-car one for every sample size). The checks under "What went wrong along the way" were separate one-off tests.

```bash
pip install -r config/requirements.txt pyarrow
python -m research.stale_prices path/to/usa_used_cars_carscom_1_6m.parquet
```

The dataset may be updated. These results use the file with SHA-256 `96d2b3f7b1eb4ff12cee22914313ebfe50fba8809e37e4e98389e0aa2b6e43e3`.
