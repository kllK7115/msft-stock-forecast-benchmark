"""Compare next-session MSFT price forecasts using a local historical CSV."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_features(path):
    data = pd.read_csv(path, usecols=["Date", "Adj Close", "Volume"])
    dates = pd.to_datetime(data["Date"].astype(str).str[:10], errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Each trading date must be present and unique")
    data = data.assign(Date=dates).sort_values("Date").set_index("Date")
    if not (np.isfinite(data).all().all()
            and data["Adj Close"].gt(0).all() and data["Volume"].ge(0).all()):
        raise ValueError("Adjusted close must be positive and volume nonnegative")
    close = data["Adj Close"]
    returns = close.pct_change()
    x = pd.DataFrame({
        "close": close,
        "lag1": close.shift(1),
        "lag2": close.shift(2),
        "lag3": close.shift(3),
        "volume": data["Volume"],
        "return": returns,
        "ma5": close.rolling(5).mean(),
        "ma10": close.rolling(10).mean(),
        "volatility5": returns.rolling(5).std(),
    }).dropna()
    y = close.shift(-1).dropna()
    x = x.loc[x.index.intersection(y.index)]
    return x, y.loc[x.index]


def forest(depth):
    return RandomForestRegressor(n_estimators=200, max_depth=depth,
                                 min_samples_leaf=2, random_state=42)


def benchmark(path):
    x, y = make_features(path)
    if len(x) < 30:
        raise ValueError("At least 30 usable rows are needed for three splits")
    train, val = int(len(x) * .70), int(len(x) * .85)
    candidates = [forest(depth) for depth in (8, 12, None)]
    for model in candidates:
        model.fit(x.iloc[:train], y.iloc[:train])
    selected = min(candidates, key=lambda model: mean_absolute_error(
        y.iloc[train:val], model.predict(x.iloc[train:val])
    ))
    test = x.iloc[val:]
    forecasts = {"Previous close (baseline)": test["close"]}
    for name, model in [
        ("Linear regression", make_pipeline(StandardScaler(), LinearRegression())),
        ("Random forest", clone(selected)),
    ]:
        forecasts[name] = model.fit(x.iloc[:val], y.iloc[:val]).predict(test)
    actual = y.iloc[val:]
    results = pd.DataFrame([
        {"model": name, "mae_usd": mean_absolute_error(actual, values),
         "rmse_usd": root_mean_squared_error(actual, values)}
        for name, values in forecasts.items()
    ]).sort_values("mae_usd")
    print(f"Modeling rows: {len(x)} | train: {train} | validation: {val-train} "
          f"| test: {len(test)} | selected forest depth: {selected.max_depth}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/test_metrics.csv"))
    args = parser.parse_args()
    results = benchmark(args.csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False, float_format="%.4f")
    print(results.to_string(index=False, float_format="%.4f"))
