# Coupon Acceptance Prediction

Capstone 1 project for [ML Zoomcamp 2026](https://github.com/DataTalksClub/machine-learning-zoomcamp).

> Work in progress.

## Problem description

_TODO_

## Dataset

[In-Vehicle Coupon Recommendation](https://archive.ics.uci.edu/dataset/603/in+vehicle+coupon+recommendation)
from the UCI Machine Learning Repository, licensed under CC BY 4.0.

- 12,684 answers to a survey that describes driving scenarios and offers a coupon
- 25 features: destination, passenger, weather, time, coupon type and expiration, and the driver's profile and habits
- Target: `Y` (1 = the driver would accept the coupon), about 57% positive

The CSV is included in this repository at `data/in-vehicle-coupon-recommendation.csv`.

## How to run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the project folder:

```bash
uv sync
```

> macOS only: XGBoost needs the OpenMP runtime (`brew install libomp`).
