from typing import Literal

import numpy as np
from option_pricing import put_call_parity
from scipy.integrate import quad

OptionType = Literal["call", "put"]


class FourierPricer:
    """
    Fourier pricing of European options using an arbitrary model
    providing a log-price characteristic function.

    Expected model interface:
        model.characteristic_function(u, t, T, Xt)

    The characteristic function must be:
        E_Q[exp(i*u*log(S_T)) | X_t = Xt]

    The model must expose constant attributes r and q.
    """

    def __init__(
        self,
        model,
        S0: float,
        K: float,
        T: float,
        Xt: np.ndarray,
        t: float = 0.0,
        option_type: OptionType | None = None,
        *,
        epsabs: float = 1e-9,
        epsrel: float = 1e-9,
        limit: int = 250,
    ):
        if S0 <= 0 or K <= 0:
            raise ValueError("S0 and K must be positive.")
        if T < t:
            raise ValueError("Maturity T must be greater than or equal to t.")
        if option_type not in (None, "call", "put"):
            raise ValueError("Invalid option type.")

        self.model = model
        self.S0 = float(S0)
        self.K = float(K)
        self.T = float(T)
        self.t = float(t)
        self.tau = self.T - self.t
        self.Xt = np.asarray(Xt, dtype=float)

        self.r = model.r
        self.q = model.q

        self.option_type = option_type
        self.epsabs = epsabs
        self.epsrel = epsrel
        self.limit = limit

        self.k = np.log(self.K)

    def characteristic_function(self, u):
        """Conditional characteristic function of log(S_T)."""
        return self.model.characteristic_function(u, self.t, self.T, self.Xt)

    def _integrate(self, integrand):
        value, _ = quad(
            integrand,
            0.0,
            np.inf,
            epsabs=self.epsabs,
            epsrel=self.epsrel,
            limit=self.limit,
        )
        return float(value)

    def _intrinsic_value(self, option_type: OptionType) -> float:
        if option_type == "call":
            return max(self.S0 - self.K, 0.0)
        return max(self.K - self.S0, 0.0)

    # ---------------------------------------------------------
    # Lewis representation
    # ---------------------------------------------------------

    def lewis_integrand(self, u: float) -> float:
        """
        Lewis representation using the characteristic function
        of log(S_T / F), where F = S0*exp((r-q)*tau).
        """
        forward = self.S0 * np.exp((self.r - self.q) * self.tau)

        z = u - 0.5j

        # Characteristic function of log(S_T / F).
        phi = np.exp(-1j * z * np.log(forward)) * self.characteristic_function(z)

        phase = np.exp(-1j * u * np.log(self.K / forward))

        return float(np.real(phase * phi) / (u**2 + 0.25))

    def lewis_call_price(self) -> float:
        forward = self.S0 * np.exp((self.r - self.q) * self.tau)

        integral = self._integrate(self.lewis_integrand)

        return float(
            self.S0 * np.exp(-self.q * self.tau)
            - np.sqrt(forward * self.K) * np.exp(-self.r * self.tau) * integral / np.pi
        )

    def call_price(self, method: str = "lewis") -> float:
        if self.tau == 0:
            return self._intrinsic_value("call")

        methods = {
            "lewis": self.lewis_call_price,
        }

        if method not in methods:
            raise ValueError(f"Unknown pricing method: {method}")

        return float(methods[method]())

    def put_price(self, method: str = "lewis") -> float:
        if self.tau == 0:
            return self._intrinsic_value("put")

        # Put-call parity with a continuous dividend yield.
        return float(
            self.call_price(method)
            - self.S0 * np.exp(-self.q * self.tau)
            + self.K * np.exp(-self.r * self.tau)
        )

    def price(self, method: str = "lewis"):
        if self.option_type == "call":
            return self.call_price(method)

        if self.option_type == "put":
            return self.put_price(method)

        return {
            "call": self.call_price(method),
            "put": self.put_price(method),
        }


def _integration_grid(
    u_max: float = 400.0,
    panel_width: float = 10.0,
    nodes_per_panel: int = 16,
):
    """Integration grid for Fourier pricing methods."""
    # should cover what is needed for these methods
    x, w = np.polynomial.legendre.leggauss(nodes_per_panel)
    # Finer panels near 0 resolve the 1/(u^2 + 1/4)-type peaks.
    edges = np.concatenate(
        [
            [0.0, 0.5, 1.0, 2.0, 4.0, 7.0],
            np.arange(10.0, u_max + panel_width, panel_width),
        ]
    )
    edges = edges[edges <= u_max]
    left, right = edges[:-1], edges[1:]
    u = (0.5 * (right - left)[:, None] * (x[None, :] + 1.0) + left[:, None]).ravel()
    weights = (0.5 * (right - left)[:, None] * w[None, :]).ravel()
    return u, weights


def lewis_call_prices(
    model,
    S0: float,
    strikes: np.ndarray,
    T: float,
    Xt: np.ndarray,
    **grid_kwargs,
) -> np.ndarray:
    """Lewis call prices for many strikes with a single maturity.
    Args:
        model: A model object with a characteristic_function method.
        S0: Current price of the underlying asset.
        strikes: Array of strike prices.
        T: Option maturity
        Xt: State variables at time t=0.
        grid_kwargs: Additional keyword arguments for the integration grid.
    Returns:
        Array of call option prices corresponding to the input strikes.
    """
    strikes = np.asarray(strikes, dtype=float)
    forward = S0 * np.exp((model.r - model.q) * T)
    u, weights = _integration_grid(**grid_kwargs)

    z = u - 0.5j
    phi = np.exp(-1j * z * np.log(forward)) * model.characteristic_function(
        z, 0.0, T, Xt
    )

    phase = np.exp(-1j * np.outer(np.log(strikes / forward), u))
    integral = np.real(phase * phi[None, :]) @ (weights / (u**2 + 0.25))

    return (
        S0 * np.exp(-model.q * T)
        - np.sqrt(forward * strikes) * np.exp(-model.r * T) * integral / np.pi
    )


PRICERS = {
    "lewis": lewis_call_prices,
    "put_call_parity": put_call_parity,
}
