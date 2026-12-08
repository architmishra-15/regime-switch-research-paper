import numpy as np
import polars as pl
import yfinance as yf

TICKERS = [
    "HDFCBANK.NS",   # Private Banking
    "ICICIBANK.NS",  # Private Banking
    "SBIN.NS",       # PSU Banking
    "TCS.NS",        # IT Services
    "INFY.NS",       # IT Services
    "RELIANCE.NS",   # Energy & Telecom Conglomerate
    "ITC.NS",        # FMCG
    "HINDUNILVR.NS", # FMCG
    "SUNPHARMA.NS",  # Pharmaceuticals
    "MARUTI.NS",     # Automobiles
    "LT.NS",         # Infrastructure & Engineering
    "TATASTEEL.NS",  # Metals & Commodities
]

def calibrate_nse_regimes(start: str = "2014-01-01", end: str = "2026-11-01"):
    # Download split/dividend-adjusted daily prices
    raw = yf.download(TICKERS, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    raw = raw.dropna(how="any").reset_index()

    df = pl.from_pandas(raw)
    clean_cols = [c.replace(".NS", "") for c in df.columns]
    df.columns = clean_cols
    assets = clean_cols[1:]

    # Compute daily log returns in Polars
    log_ret = df.select([
        pl.col("Date"),
        *[(pl.col(c) / pl.col(c).shift(1)).log().alias(c) for c in assets]
    ]).drop_nulls()

    R = log_ret.select(assets).to_numpy()  # Shape: (T, 12)
    eq_market = R.mean(axis=1)

    # Identify Crisis regimes: top 15% of 21-day rolling market volatility
    rolling_vol = np.array([
        eq_market[max(0, i - 20):i + 1].std() * np.sqrt(252)
        for i in range(len(eq_market))
    ])
    crisis_mask = rolling_vol > np.quantile(rolling_vol, 0.85)

    R_calm = R[~crisis_mask]
    R_crisis = R[crisis_mask]

    def summary_stats(ret_matrix, label):
        ann_mu = ret_matrix.mean(axis=0) * 252
        ann_vol = ret_matrix.std(axis=0) * np.sqrt(252)
        corr = np.corrcoef(ret_matrix, rowvar=False)
        avg_off_diag_corr = (corr.sum() - len(assets)) / (len(assets) * (len(assets) - 1))
        print(f"--- {label} ({len(ret_matrix)} trading days) ---")
        print(f"Mean Ann Drift : {ann_mu.mean():.2%} (range: {ann_mu.min():.2%} to {ann_mu.max():.2%})")
        print(f"Mean Ann Vol   : {ann_vol.mean():.2%} (range: {ann_vol.min():.2%} to {ann_vol.max():.2%})")
        print(f"Avg Pairwise ρ : {avg_off_diag_corr:.3f}\n")
        return ann_mu, ann_vol, corr

    mu_calm, vol_calm, corr_calm = summary_stats(R_calm, "CALM REGIME")
    mu_crisis, vol_crisis, corr_crisis = summary_stats(R_crisis, "CRISIS REGIME")

    return {
        "assets": assets,
        "returns": R,
        "calm": (mu_calm, vol_calm, corr_calm),
        "crisis": (mu_crisis, vol_crisis, corr_crisis),
    }

if __name__ == "__main__":
    calibrate_nse_regimes()
