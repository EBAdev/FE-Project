import numpy as np
import pandas as pd

from option_pricing import implied_call_price, implied_put_price, implied_volatility


def load_calibrated_parameters(file_path, parameter_names):
    """Load calibrated SVJJ parameters from CSV."""

    parameters = pd.read_csv(
        file_path,
        index_col=0,
    )["value"]

    return parameters.loc[parameter_names].to_numpy(dtype=float)


def create_model(Model, parameter_names, params, r, q):
    parameters = dict(zip(parameter_names, params))

    return Model(
        r=r,
        q=q,
        **parameters,
    )


def calculate_market_iv(market_data, price_underlying, q, r_by_maturity):
    """Calculate implied volatilities for market call and put prices."""

    market_data = market_data.dropna(subset=["Mid"]).copy()

    r = market_data["exdate"].map(lambda d: r_by_maturity[pd.Timestamp(d)]).to_numpy(float)
    iv, valid = implied_volatility(
        market_data["Mid"].to_numpy(float),
        price_underlying,
        market_data["Strike"].to_numpy(float),
        market_data["time_to_maturity"].to_numpy(float),
        r,
        q,
        (market_data["cp_flag"] == "C").to_numpy(),
    )
    market_ivs = np.where(valid, iv, np.nan)

    market_data["implied_vol"] = market_ivs

    # Calculate market log-moneyness.
    market_data["log_moneyness"] = np.log(market_data["Strike"] / price_underlying)

    return market_data


def surface_iv_from_calls(call_prices, S0, strikes, T, r, q, min_price=1e-6):
    """
    Implied vols for a row of model call prices, robust to Fourier noise.

    Out-of-the-money options are inverted (puts below the underlying, calls above)
    """
    prices = np.asarray(call_prices, dtype=float)
    strikes = np.asarray(strikes, dtype=float)

    # Put-call parity for the OTM-put side, then back to a call price.
    puts = implied_put_price(S0, prices, strikes, T, r, q)
    prices = np.where(strikes < S0, implied_call_price(S0, puts, strikes, T, r, q), prices)
    ok = np.isfinite(prices) & (np.where(strikes < S0, puts, prices) >= min_price)

    iv, valid = implied_volatility(prices, S0, strikes, T, r, q, is_call=True)

    return np.where(ok & valid & (iv > 1e-4), iv, np.nan)
