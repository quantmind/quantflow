from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import newton
from scipy.stats import norm
from typing_extensions import Annotated, Doc

from ..utils.types import BoolArray, Float, FloatArray, FloatArrayLike, maybe_float


class ImpliedVol(NamedTuple):
    """Result of implied volatility calculation"""

    value: Float
    """The implied volatility in decimals (0.2 for 20%)"""
    converged: bool
    """Whether the root finding algorithm converged"""


class ImpliedVols(NamedTuple):
    """Result of root finding algorithm"""

    values: FloatArray
    """Array of implied volatilities in decimals (0.2 for 20%)"""
    converged: BoolArray
    """Array indicating whether the root finding algorithm converged for each
    implied volatility"""

    def single(self) -> ImpliedVol:
        """Return the first implied volatility and convergence status a
        a single ImpliedVol"""
        if len(self.values) != 1 or len(self.converged) != 1:
            raise ValueError("Expected exactly one root and convergence status")
        return ImpliedVol(value=self.values[0], converged=self.converged[0])


class BlackSensitivities(BaseModel, frozen=True, arbitrary_types_allowed=True):
    """Black model sensitivities (Greeks) for a single option or array of options"""

    iv: FloatArrayLike = Field(description="Implied Black volatility (0.1 for 10%)")
    price: FloatArrayLike = Field(description="Option price in forward space")
    delta: FloatArrayLike = Field(
        description="Change in price per unit change in forward"
    )
    gamma: FloatArrayLike = Field(
        description="Change in delta per unit relative change in forward"
    )
    vega: FloatArrayLike = Field(
        description="Change in price per unit change in volatility"
    )
    volga: FloatArrayLike = Field(
        description="Change in vega per unit change in volatility"
    )
    vanna: FloatArrayLike = Field(
        description="Change in delta per unit change in volatility"
    )
    theta: FloatArrayLike = Field(
        description="Change in price per unit time (negative = time decay)"
    )

    @classmethod
    def calculate(
        cls,
        k: Annotated[FloatArrayLike, Doc("Vector or single value of log-strikes")],
        ttm: Annotated[FloatArrayLike, Doc("Time to maturity")],
        s: Annotated[FloatArrayLike, Doc("Call/put flag (1 for call, -1 for put)")],
        iv: Annotated[
            FloatArrayLike | None, Doc("Implied volatility (0.2 for 20%)")
        ] = None,
        price: Annotated[
            FloatArrayLike | None, Doc("Option price in forward space")
        ] = None,
    ) -> BlackSensitivities:
        r"""Calculate Black model sensitivities (Greeks) in forward space.
        Either the implied volatility `iv` or the option `price` must be provided.
        If both are provided, the implied volatility will be used.

        \begin{equation}
        \begin{aligned}
            \Delta &= \frac{\partial O_s}{\partial F}
                = N(d_1) - \frac{1-s}{2} \\
            \Gamma &= F \frac{\partial^2 O_s}{\partial F^2}
                = \frac{n(d_1)}{\sigma\sqrt{\tau}} \\
            \nu &= \frac{\partial o_s}{\partial \sigma}
                = n(d_1)\sqrt{\tau} \\
            \text{volga} &= \frac{\partial \nu}{\partial \sigma}
                = \nu \cdot \frac{d_1 d_2}{\sigma} \\
            \text{vanna} &= \frac{\partial \Delta}{\partial \sigma}
                = -\frac{n(d_1) d_2}{\sigma} \\
            \Theta &= -\frac{\partial o_s}{\partial \tau}
                = -\frac{n(d_1)\sigma}{2\sqrt{\tau}}
        \end{aligned}
        \end{equation}

        where $o_s$ is the option price in
        [forward space](../../glossary.md#forward-space) indexed by the
        call/put flag $s$ ($o_1 = c$ the call, $o_{-1} = p$ the put),
        $O_s = F\, o_s$ is the undiscounted option price in currency units
        for forward $F$, with the derivative in $\Delta$ taken at fixed
        strike $K$.
        $N$ and $n$ are the CDF and PDF of the
        [standard normal distribution](../../glossary.md#standard-normal-distribution)
        and $d_1$, $d_2$ are defined in [black_price][...black_price].
        """
        if iv is None:
            if price is None:
                raise ValueError(
                    "Either implied volatility or option price must be provided"
                )
            result = implied_black_volatility(
                k=k,
                price=price,
                ttm=ttm,
                initial_sigma=0.2,
                call_put=s,
            )
            is_scalar_out = (
                np.broadcast_shapes(
                    np.shape(k), np.shape(price), np.shape(ttm), np.shape(s)
                )
                == ()
            )
            iv = result.single().value if is_scalar_out else result.values
        else:
            price = black_price(k, iv, ttm, s)
        terms = _black_terms(k, iv, ttm)
        s_arr = np.asarray(s, dtype=float)
        npd1 = norm.pdf(terms.d1)
        nd1 = norm.cdf(terms.d1)
        intrinsic_nd1 = np.where(terms.k < 0.0, 1.0, np.where(terms.k > 0.0, 0.0, 0.5))
        vega = np.where(terms.zero_deg, 0.0, npd1 * terms.safe_sqrt_ttm)
        delta = np.where(terms.zero_deg, intrinsic_nd1, nd1) - 0.5 * (1.0 - s_arr)
        gamma = np.where(terms.zero_deg, 0.0, npd1 / terms.safe_sig)
        safe_iv = np.where(terms.pos, terms.sigma, 1.0)
        volga = np.where(terms.zero_deg, 0.0, vega * terms.d1 * terms.d2 / safe_iv)
        vanna = np.where(terms.zero_deg, 0.0, -npd1 * terms.d2 / safe_iv)
        theta = np.where(
            terms.zero_deg, 0.0, -npd1 * terms.sigma / (2.0 * terms.safe_sqrt_ttm)
        )
        return cls(
            iv=maybe_float(terms.sigma),
            price=maybe_float(np.asarray(price, dtype=float)),
            delta=maybe_float(delta),
            gamma=maybe_float(gamma),
            vega=maybe_float(vega),
            volga=maybe_float(volga),
            vanna=maybe_float(vanna),
            theta=maybe_float(theta),
        )


class _BlackTerms(NamedTuple):
    k: FloatArray
    sigma: FloatArray
    ttm: FloatArray
    pos: BoolArray
    zero_deg: BoolArray
    safe_sig: FloatArray
    safe_sqrt_ttm: FloatArray
    d1: FloatArray
    d2: FloatArray


def _black_terms(
    k: FloatArrayLike,
    sigma: FloatArrayLike,
    ttm: FloatArrayLike,
) -> _BlackTerms:
    k_arr = np.asarray(k, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)
    ttm_arr = np.asarray(ttm, dtype=float)
    pos = (sigma_arr > 0.0) & (ttm_arr > 0.0)
    zero_deg = (sigma_arr <= 0.0) | (ttm_arr <= 0.0)
    sig2 = np.where(pos, sigma_arr * sigma_arr * ttm_arr, 1.0)
    safe_sig = np.sqrt(sig2)
    safe_sqrt_ttm = np.where(pos, np.sqrt(np.where(pos, ttm_arr, 1.0)), 1.0)
    d1 = (-k_arr + 0.5 * sig2) / safe_sig
    d2 = d1 - safe_sig
    return _BlackTerms(
        k=k_arr,
        sigma=sigma_arr,
        ttm=ttm_arr,
        pos=pos,
        zero_deg=zero_deg,
        safe_sig=safe_sig,
        safe_sqrt_ttm=safe_sqrt_ttm,
        d1=d1,
        d2=d2,
    )


def black_call(
    k: Annotated[FloatArrayLike, Doc("Vector or single value of log-strikes")],
    sigma: Annotated[
        FloatArrayLike,
        Doc(
            "Corresponding vector or single value of implied volatilities "
            "(0.2 for 20%)"
        ),
    ],
    ttm: Annotated[
        FloatArrayLike, Doc("Corresponding vector or single value of Time to Maturity")
    ],
) -> FloatArrayLike:
    kk = np.asarray(k)
    return black_price(kk, np.asarray(sigma), np.asarray(ttm), np.ones(kk.shape))


def black_price(
    k: Annotated[
        FloatArrayLike,
        Doc("Vector or single value of log-strikes"),
    ],
    sigma: Annotated[
        FloatArrayLike,
        Doc(
            (
                "Corresponding vector or single value of "
                "implied volatilities (0.2 for 20%)"
            )
        ),
    ],
    ttm: Annotated[
        FloatArrayLike, Doc("Corresponding vector or single value of Time to Maturity")
    ],
    s: Annotated[
        FloatArrayLike,
        Doc(
            "Corresponding vector or single value of call/put flag "
            "(1 for call, -1 for put)"
        ),
    ],
) -> FloatArray:
    r"""Calculate the undiscounted Black call/put option prices in forward terms
    from the following params

    \begin{equation}
    \begin{aligned}
        c &= \frac{C}{D_\tau F_\tau} = N(d_1) - e^k N(d_2) \\
        p &= \frac{P}{D_\tau F_\tau} = -N(-d_1) + e^k N(-d_2) \\
        d_1 &= \frac{-k + \frac{\sigma^2 \tau}{2}}{\sigma \sqrt{\tau}} \\
        d_2 &= d_1 - \sigma \sqrt{\tau}
    \end{aligned}
    \end{equation}

    where $N$ is the CDF of the
    [standard normal distribution](../../glossary.md#standard-normal-distribution).

    The results are option prices divided by the forward price also known as
    option prices in forward terms. These are non-dimensional prices
    that can be easily converted to actual option prices by multiplying with the
    forward price of the underlying asset at time to maturity $\tau$
    and a suitable discount factor if interest rates are non-zero.
    """
    terms = _black_terms(k, sigma, ttm)
    s_arr = np.asarray(s, dtype=float)
    bs_price = s_arr * norm.cdf(s_arr * terms.d1) - s_arr * np.exp(terms.k) * norm.cdf(
        s_arr * terms.d2
    )
    intrinsic = np.maximum(s_arr * (1.0 - np.exp(terms.k)), 0.0)
    return np.where(terms.zero_deg, intrinsic, bs_price)


def black_vega(
    k: Annotated[
        FloatArrayLike,
        Doc("Vector or single value of log-strikes"),
    ],
    sigma: Annotated[
        FloatArrayLike,
        Doc(
            "Corresponding vector or single value of implied volatilities (0.2 for 20%)"
        ),
    ],
    ttm: Annotated[
        FloatArrayLike, Doc("Corresponding vector or single value of Time to Maturity")
    ],
) -> FloatArrayLike:
    r"""Calculate the Black option vega from the log-strikes,
    volatility and time to maturity. The vega is the same for calls and puts.

    \begin{equation}
    \begin{aligned}
        \nu &= \frac{\partial c}{\partial \sigma} \\
            &= \frac{\partial p}{\partial \sigma}\\
            &= n(d_1) \sqrt{\tau}
    \end{aligned}
    \end{equation}

    where $n$ is the PDF of the
    [standard normal distribution](../../glossary.md#standard-normal-distribution)
    and $d_1$ is defined in [black_price][..black_price].

    Same formula for both calls and puts.
    """
    terms = _black_terms(k, sigma, ttm)
    return np.where(terms.zero_deg, 0.0, norm.pdf(terms.d1) * terms.safe_sqrt_ttm)


def implied_black_volatility(
    k: Annotated[
        FloatArrayLike,
        Doc("Vector or scalar of log strikes"),
    ],
    price: Annotated[
        FloatArrayLike,
        Doc(
            "Corresponding vector or scalar of option price in forward terms "
            "(price divided by forward price)"
        ),
    ],
    ttm: Annotated[
        FloatArrayLike,
        Doc("Corresponding vector or single value of Time to Maturity"),
    ],
    initial_sigma: Annotated[
        FloatArrayLike,
        Doc("Corresponding vector or single value of initial volatility"),
    ],
    call_put: Annotated[
        FloatArrayLike,
        Doc(
            "Corresponding vector or single value of call/put flag "
            "(1 for call, -1 for put)"
        ),
    ],
) -> ImpliedVols:
    """Calculate the implied black volatility via Newton's method

    It returns a [ImpliedVols][quantflow.options.bs.ImpliedVols] object which
    contains the implied volatility and convergence status.
    Implied volatility is in decimals (0.2 for 20%).
    """
    shape = np.broadcast_shapes(
        np.shape(k),
        np.shape(price),
        np.shape(ttm),
        np.shape(initial_sigma),
        np.shape(call_put),
    )
    if shape:
        k_arr: FloatArrayLike = np.broadcast_to(np.asarray(k, dtype=float), shape)
        price_arr: FloatArrayLike = np.broadcast_to(
            np.asarray(price, dtype=float), shape
        )
        ttm_arr: FloatArrayLike = np.broadcast_to(np.asarray(ttm, dtype=float), shape)
        cp_arr: FloatArrayLike = np.broadcast_to(
            np.asarray(call_put, dtype=float), shape
        )
        x0: FloatArrayLike = np.broadcast_to(
            np.asarray(initial_sigma, dtype=float), shape
        ).copy()
    else:
        k_arr = float(k)
        price_arr = float(price)
        ttm_arr = float(ttm)
        cp_arr = float(call_put)
        x0 = float(initial_sigma)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = newton(
            lambda x: black_price(k_arr, x, ttm_arr, cp_arr) - price_arr,
            x0,
            fprime=lambda x: black_vega(k_arr, x, ttm_arr),
            full_output=True,
            disp=False,
        )
    if hasattr(result, "root"):
        return ImpliedVols(
            values=np.asarray(result.root, dtype=float),
            converged=np.asarray(result.converged, dtype=bool),
        )
    values = np.atleast_1d(np.asarray(result[0], dtype=float))
    converged = bool(result[1].converged)
    return ImpliedVols(
        values=values,
        converged=np.full(values.shape, converged, dtype=bool),
    )
