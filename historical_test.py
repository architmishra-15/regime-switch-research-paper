"""Run from any directory: python historical_test.py. Dependencies: pandas,
numpy, scipy, hmmlearn. Raw Yahoo responses are cached for offline reproducibility.
"""
from pathlib import Path
import json
import hashlib
import urllib.request
import urllib.parse
import numpy as np
import pandas as pd
from calibrate_hmm import DEFAULT_SYMBOLS, fit_hmm, filtered_predictive_probs
from symmetric_band_benchmark import best_band, exact_rate

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data"
PAIR = ["HDFCBANK", "TCS"]
COST = 0.001


def load_prices(symbol):
    cache = DATA / "raw" / (symbol + ".json")
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        payload = cache.read_bytes()
    else:
        base = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}.NS"
        params = dict(period1=1388534400, period2=1767225600, interval="1d", events="div,splits")
        url = base + "?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
    result = json.loads(payload)["chart"]["result"][0]
    assert result["meta"]["symbol"] == symbol + ".NS"
    dates = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert("Asia/Kolkata").tz_localize(None).normalize()
    frame = pd.DataFrame(result["indicators"]["quote"][0], index=dates)
    frame["adjusted"] = result["indicators"]["adjclose"][0]["adjclose"]
    frame = frame.dropna(subset=["close", "adjusted"]).sort_index()
    assert frame.index.is_unique and frame.index.min() <= pd.Timestamp("2014-01-03")
    assert frame.index.max() == pd.Timestamp("2025-12-31")
    assert (frame[["close", "adjusted"]] > 0).all().all()
    factor = frame.adjusted / frame.close
    frame["rawclose"] = frame.close
    for col in ["open", "high", "low", "close"]:
        frame[col] *= factor
    frame.columns = frame.columns.str.capitalize()
    frame.index.name = "Date"
    for year, part in frame.groupby(frame.index.year):
        folder = DATA / str(year)
        folder.mkdir(exist_ok=True)
        part.to_csv(folder / (symbol + ".csv"))
    if not cache.exists():
        temp = cache.with_suffix(".tmp")
        temp.write_bytes(payload)
        temp.replace(cache)
    events = result.get("events", {})
    audit = dict(Symbol=symbol, Start=str(dates.min().date()), End=str(dates.max().date()),
                 Rows=len(frame), Dividends=len(events.get("dividends", {})),
                 Splits=len(events.get("splits", {})), MinAdjustment=factor.min(),
                 MaxAdjustment=factor.max(), SHA256=hashlib.sha256(payload).hexdigest())
    return frame.Close, audit


def run_strategy(pair_returns, regimes, strategy, width):
    wealth, weight = 1.0, 0.5
    rows = []
    for (date, (r1, r2)), regime in zip(pair_returns.iterrows(), regimes):
        growth = weight * (1 + r1) + (1 - weight) * (1 + r2)
        drifted = weight * (1 + r1) / growth
        target = drifted
        if strategy == "daily":
            target = 0.5
        elif strategy == "band":
            target = np.clip(drifted, 0.5 - width, 0.5 + width)
        # Fee is paid from asset 2. Solve for the transfer to asset 1 that
        # delivers the requested weight after the fee reduces total wealth.
        diff = target - drifted
        traded = abs(diff) / (1 + np.sign(diff) * target * COST)
        fee = COST * traded
        pretrade = wealth * growth
        net = growth * (1 - fee)
        rows.append((date, strategy, regime, net - 1, pretrade * fee, traded, wealth * net))
        wealth *= net
        weight = target
    return rows


def main():
    prices, metadata = {}, []
    for symbol in DEFAULT_SYMBOLS:
        prices[symbol], audit = load_prices(symbol)
        metadata.append(audit)
    panel = pd.DataFrame(prices)
    for item in metadata:
        item["MissingUnionDates"] = int(panel[item["Symbol"]].isna().sum())
    pd.DataFrame(metadata).to_csv(DATA / "manifest.csv", index=False)
    panel.isna().loc[panel.isna().any(axis=1)].to_csv(DATA / "missing_dates.csv")
    shared = panel.dropna()
    r = np.log(shared).diff().dropna()
    train = r.loc[:"2021"]
    model = fit_hmm(train.to_numpy())
    probs = filtered_predictive_probs(model, r.to_numpy())
    labels = pd.DataFrame(probs, index=r.index, columns=["calm_prob", "crisis_prob"]).loc["2022":]
    labels.to_csv(ROOT / "regime_predictions.csv")
    model_params = dict(symbols=DEFAULT_SYMBOLS, training_days=len(train), means=model.means_.tolist(),
                        daily_covariances=model.covars_.tolist(), transition=model.transmat_.tolist(),
                        initial=model.startprob_.tolist())
    (ROOT / "training_model.json").write_text(json.dumps(model_params, indent=2))
    width, _ = best_band(lambda b: exact_rate(b, COST, 1.0))
    returns = np.expm1(r.loc[labels.index, PAIR])
    rows = []
    for strategy in ["hold", "daily", "band"]:
        rows.extend(run_strategy(returns, labels.idxmax(axis=1), strategy, width))
    daily = pd.DataFrame(rows, columns=["Date", "Strategy", "Regime", "Return", "Fee", "Turnover", "Wealth"])
    daily.to_csv(ROOT / "daily.csv", index=False)
    def summary(group):
        return dict(days=len(group), net_return=np.expm1(np.log1p(group.Return).sum()),
                    fees_per_initial_unit=group.Fee.sum(), turnover=group.Turnover.sum())
    for keys, name in [(["Strategy"], "results"), (["Strategy", "Regime"], "by_regime")]:
        result = pd.DataFrame([dict(zip(keys, k), **summary(g)) for k, g in daily.groupby(keys)
                               for k in [k if isinstance(k, tuple) else (k,)]])
        result.to_csv(ROOT / (name + ".csv"), index=False)
        print(result.to_string(index=False))
    check = daily[daily.Strategy == "hold"].Wealth.iloc[-1]
    np.testing.assert_allclose(check, (1 + returns).prod().mean(), rtol=1e-10)
    assert daily.groupby("Strategy").size().eq(len(labels)).all()
    print("Common price dates:", len(shared), "training returns:", len(train), "test returns:", len(labels))


if __name__ == "__main__":
    main()


