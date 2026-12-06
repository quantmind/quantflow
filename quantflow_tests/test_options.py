import math
from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
import pytest
from ccy.core.daycounter import DayCounter

from quantflow.dists.distributions1d import DoubleExponential
from quantflow.options import bs
from quantflow.options.calibration import (
    DoubleHestonCalibration,
    DoubleHestonJCalibration,
    HestonCalibration,
    HestonJCalibration,
    ModelCalibrationEntryKey,
    OptionEntry,
)
from quantflow.options.inputs import OptionInput
from quantflow.options.pricer import OptionPricer
from quantflow.options.surface import (
    OptionMetadata,
    OptionPrice,
    OptionType,
    VolSurface,
    surface_from_inputs,
)
from quantflow.sp.heston import DoubleHeston, DoubleHestonJ, Heston, HestonJ
from quantflow.utils.dates import utcnow
from quantflow_tests.utils import has_plotly

a = np.asarray
CROSS_SECTIONS = 8


def _make_option(
    strike: float,
    forward: float,
    *,
    price: Decimal = Decimal(0),
    option_type: OptionType = OptionType.CALL,
    ref_date: datetime | None = None,
    maturity: datetime | None = None,
) -> OptionPrice:
    ref_date = ref_date or utcnow()
    maturity = maturity or ref_date + timedelta(days=365)
    day_counter = DayCounter.ACTACT
    return OptionPrice(
        price=Decimal(str(price)),
        iv=0.5,
        forward=Decimal(str(forward)),
        ttm=day_counter.dcf(ref_date, maturity),
        meta=OptionMetadata(
            strike=Decimal(str(strike)),
            option_type=option_type,
            maturity=maturity,
        ),
    )


@pytest.fixture
def heston() -> OptionPricer[Heston]:
    return OptionPricer(model=Heston.create(vol=0.5, kappa=1, sigma=0.8, rho=0))


def test_atm_black_pricing_multi():
    k = np.asarray([-0.1, 0, 0.1])
    price = bs.black_call(k, sigma=0.2, ttm=0.4)
    result = bs.implied_black_volatility(
        k, price, ttm=0.4, initial_sigma=0.5, call_put=1
    )
    assert len(result.values) == 3
    assert len(result.converged) == 3
    for value in result.values:
        assert pytest.approx(value) == 0.2


@pytest.mark.parametrize("ttm", [0.4, 0.8, 1.4, 2])
def test_atm_black_pricing(ttm):
    price = bs.black_call(0, 0.2, ttm)
    result = bs.implied_black_volatility(0, price, ttm, 0.5, 1).single()
    assert pytest.approx(result.value) == 0.2


@pytest.mark.parametrize("ttm", [0.4, 0.8, 1.4, 2])
def test_otm_black_pricing(ttm):
    price = bs.black_call(math.log(1.1), 0.25, ttm)
    result = bs.implied_black_volatility(math.log(1.1), price, ttm, 0.5, 1).single()
    assert pytest.approx(result.value) == 0.25


@pytest.mark.parametrize("ttm", [0.4, 0.8, 1.4, 2])
def test_itm_black_pricing(ttm):
    price = bs.black_call(math.log(0.9), 0.25, ttm)
    result = bs.implied_black_volatility(math.log(0.9), price, ttm, 0.5, 1)
    assert pytest.approx(result[0]) == 0.25


def test_ditm_black_pricing():
    price = bs.black_call(math.log(0.6), 0.25, 1)
    assert pytest.approx(price, 0.01) == 0.4
    result = bs.implied_black_volatility(math.log(0.6), price, 1, 0.5, 1)
    assert pytest.approx(result[0]) == 0.25


@pytest.mark.parametrize("s", [1.0, -1.0])
@pytest.mark.parametrize("ttm", [0.25, 0.8, 2.0])
def test_black_sensitivities_finite_difference(s: float, ttm: float):
    k = 0.1
    iv = 0.35
    greeks = bs.BlackSensitivities.calculate(k=k, ttm=ttm, s=s, iv=iv)
    h = 1e-5

    def price(forward: float = 1.0, sigma: float = iv, t: float = ttm) -> float:
        return float(forward * bs.black_price(k - np.log(forward), sigma, t, s))

    def delta_of(sigma: float) -> float:
        return (price(1 + h, sigma) - price(1 - h, sigma)) / (2 * h)

    delta = (price(1 + h) - price(1 - h)) / (2 * h)
    gamma = (price(1 + h) - 2 * price() + price(1 - h)) / h**2
    vega = (price(sigma=iv + h) - price(sigma=iv - h)) / (2 * h)
    volga = (price(sigma=iv + h) - 2 * price() + price(sigma=iv - h)) / h**2
    vanna = (delta_of(iv + h) - delta_of(iv - h)) / (2 * h)
    theta = -(price(t=ttm + h) - price(t=ttm - h)) / (2 * h)

    assert greeks.delta == pytest.approx(delta, rel=1e-4)
    assert greeks.gamma == pytest.approx(gamma, rel=1e-3)
    assert greeks.vega == pytest.approx(vega, rel=1e-4)
    assert greeks.volga == pytest.approx(volga, rel=1e-3)
    assert greeks.vanna == pytest.approx(vanna, rel=1e-3)
    assert greeks.theta == pytest.approx(theta, rel=1e-4)


def test_implied_black_volatility_dtypes_and_broadcasting() -> None:
    # Integer log-strikes with float scalar initial_sigma (2+ and length-1)
    k_int = np.array([0, 1])
    prices = bs.black_price(k_int, 0.25, 1.0, 1)
    res_int = bs.implied_black_volatility(k_int, prices, 1.0, 0.2, 1)
    assert res_int.converged.dtype == bool
    assert res_int.converged.all()
    np.testing.assert_allclose(res_int.values, [0.25, 0.25])

    k_len1 = np.array([0])
    res_len1 = bs.implied_black_volatility(
        k_len1, bs.black_price(k_len1, 0.25, 1.0, 1), 1.0, 0.2, 1
    )
    assert res_len1.converged.dtype == bool
    assert bool(res_len1.converged[0]) is True
    assert res_len1.values[0] == pytest.approx(0.25)

    # Scalar k broadcast against array ttm/price
    ttms = np.array([0.5, 1.0])
    vols = np.array([0.2, 0.3])
    res_bc = bs.implied_black_volatility(
        0.0, bs.black_price(0.0, vols, ttms, 1), ttms, 0.2, 1
    )
    assert res_bc.converged.all()
    np.testing.assert_allclose(res_bc.values, vols)

    # Non-converged scalar returns boolean False rather than RootResults object
    res_bad = bs.implied_black_volatility(0.0, 2.0, 1.0, 0.2, 1)
    assert res_bad.converged.dtype == bool
    assert bool(res_bad.converged[0]) is False


def test_black_sensitivities_zero_expiry_and_zero_vol() -> None:
    ks = np.array([-0.1, 0.0, 0.1])
    g_ttm0 = bs.BlackSensitivities.calculate(k=ks, ttm=0.0, s=1.0, iv=0.2)
    np.testing.assert_allclose(g_ttm0.price, [1.0 - np.exp(-0.1), 0.0, 0.0])
    np.testing.assert_allclose(g_ttm0.delta, [1.0, 0.5, 0.0])
    np.testing.assert_allclose(g_ttm0.gamma, 0.0)
    np.testing.assert_allclose(g_ttm0.vega, 0.0)
    np.testing.assert_allclose(g_ttm0.volga, 0.0)
    np.testing.assert_allclose(g_ttm0.vanna, 0.0)
    np.testing.assert_allclose(g_ttm0.theta, 0.0)

    g_iv0 = bs.BlackSensitivities.calculate(k=-0.1, ttm=1.0, s=-1.0, iv=0.0)
    assert g_iv0.price == 0.0
    assert g_iv0.delta == 0.0
    assert g_iv0.gamma == 0.0
    assert g_iv0.vega == 0.0
    assert g_iv0.volga == 0.0
    assert g_iv0.vanna == 0.0
    assert g_iv0.theta == 0.0

    # Scalar price broadcast against array k
    g_from_price = bs.BlackSensitivities.calculate(
        k=np.array([-0.1, 0.1]),
        ttm=1.0,
        s=1.0,
        price=0.1,
    )
    assert np.asarray(g_from_price.iv).shape == (2,)


@pytest.mark.skip(reason="Failing test, needs investigation")
def test_vol_surface(vol_surface: VolSurface):
    assert vol_surface.ref_date
    ts = vol_surface.term_structure()
    assert len(ts) == CROSS_SECTIONS
    options = vol_surface.options_df()
    crosses = []
    for index in range(0, len(vol_surface.maturities)):
        crosses.append(vol_surface.options_df(index=index))
    assert len(crosses) == CROSS_SECTIONS
    assert len(options) == sum(len(cross) for cross in crosses)


def test_term_structure(vol_surface: VolSurface) -> None:
    ts = vol_surface.term_structure()
    assert len(ts) == len(vol_surface.maturities)
    assert list(ts.columns) == [
        "maturity",
        "ttm",
        "forward",
        "implied_forward",
        "forward_basis",
        "rate",
        "bid_ask_spread",
        "basis",
        "open_interest",
        "volume",
    ]
    assert (ts["ttm"] > 0).all()
    assert ts["ttm"].is_monotonic_increasing


def test_trim(vol_surface: VolSurface) -> None:
    n = len(vol_surface.maturities)
    assert n > 2

    trimmed = vol_surface.trim(2)
    assert len(trimmed.maturities) == 2
    assert trimmed.maturities == vol_surface.maturities[-2:]
    assert trimmed.spot == vol_surface.spot
    assert trimmed.ref_date == vol_surface.ref_date


def test_trim_full(vol_surface: VolSurface) -> None:
    n = len(vol_surface.maturities)
    trimmed = vol_surface.trim(n)
    assert trimmed == vol_surface


def test_inputs_ivs(vol_surface: VolSurface) -> None:
    vol_surface.bs()
    inputs = vol_surface.inputs()
    option_inputs = [i for i in inputs.inputs if isinstance(i, OptionInput)]
    assert option_inputs
    assert all(i.iv_bid is not None or i.iv_ask is not None for i in option_inputs)
    converged = [
        i for i in option_inputs if i.iv_bid is not None and i.iv_ask is not None
    ]
    assert converged


def test_inputs_ivs_rounded(vol_surface: VolSurface) -> None:
    vol_surface.bs()
    inputs = vol_surface.inputs()
    option_inputs = [i for i in inputs.inputs if isinstance(i, OptionInput)]
    for opt in option_inputs:
        for iv in (opt.iv_bid, opt.iv_ask):
            if iv is not None:
                v = float(iv)
                assert v == round(v, 7)


def test_same_vol_surface(vol_surface: VolSurface):
    inputs = vol_surface.inputs()
    vol_surface2 = surface_from_inputs(inputs)
    assert vol_surface == vol_surface2


def test_black_vol(vol_surface: VolSurface):
    options = vol_surface.option_list(index=1)
    for option in options:
        assert option.price_time > 0

    vol_surface.bs(index=1)
    converged = vol_surface.option_list(converged=True, index=1)
    assert converged
    # calculate the black price now
    prices = vol_surface.calc_bs_prices(index=1)
    assert len(converged) == len(prices)
    for o, price in zip(converged, prices):
        assert pytest.approx(float(o.price)) == price


def test_call_put_parity():
    option = _make_option(100, 100).calculate_price()
    assert option.log_strike == 0
    assert option.price == option.call_price
    option2 = _make_option(100, 100, option_type=OptionType.PUT).calculate_price()
    assert option2.price == option2.put_price
    assert option2.price == option.put_price
    assert option2.call_price == option.price


def test_call_put_parity_otm():
    option = _make_option(105, 100).calculate_price()
    assert option.log_strike > 0
    assert option.price == option.call_price
    option2 = _make_option(105, 100, option_type=OptionType.PUT).calculate_price()
    assert option2.price == option2.put_price
    assert option2.price == pytest.approx(option.put_price)
    assert option2.call_price == pytest.approx(option.price)


def test_calibration_setup(vol_surface: VolSurface, heston: OptionPricer[Heston]):
    cal: HestonCalibration[Heston] = HestonCalibration(
        pricer=heston, vol_surface=vol_surface
    )
    assert cal.ref_date == vol_surface.ref_date
    assert cal.options
    vol_range = cal.iv_range()
    assert vol_range.lb < vol_range.ub
    assert vol_range.lb > 0
    assert vol_range.ub < 10


def test_calibration(vol_surface: VolSurface, heston: OptionPricer[Heston]):
    vol_surface.maturities = vol_surface.maturities[1:]
    cal: HestonCalibration[Heston] = HestonCalibration(
        pricer=heston, vol_surface=vol_surface
    )
    cal.fit()
    if has_plotly:
        assert cal.plot(index=2) is not None


def _synthetic_options(
    pricer: OptionPricer, ref_date: datetime
) -> dict[ModelCalibrationEntryKey, OptionEntry]:
    ttms = [0.25, 0.5, 1.0, 2.0]
    moneynesses = np.linspace(-0.3, 0.3, 11)
    options: dict[ModelCalibrationEntryKey, OptionEntry] = {}
    for ttm in ttms:
        maturity = ref_date + timedelta(days=round(ttm * 365))
        log_strikes = moneynesses * np.sqrt(ttm)
        for k in log_strikes:
            price = float(pricer.maturity(ttm).pricing.call_price(np.asarray([k]))[0])
            strike = round(np.exp(k), 6)
            key = ModelCalibrationEntryKey(
                maturity=maturity, strike=Decimal(str(strike))
            )
            op = _make_option(
                strike=strike,
                forward=1.0,
                price=Decimal(str(round(price, 8))),
                ref_date=ref_date,
                maturity=maturity,
            )
            entry = OptionEntry(ttm=ttm, log_strike=float(k))
            entry.options.append(op)
            options[key] = entry
    return options


def test_calibration_synthetic(vol_surface: VolSurface) -> None:
    """Calibration recovers known Heston parameters from synthetic prices."""
    true_vol = 0.3
    true_kappa = 2.0
    true_sigma = 0.5
    true_rho = -0.7
    true_pricer = OptionPricer(
        model=Heston.create(
            vol=true_vol, kappa=true_kappa, sigma=true_sigma, rho=true_rho
        )
    )
    options = _synthetic_options(true_pricer, vol_surface.ref_date)
    perturbed = OptionPricer(
        model=Heston.create(vol=0.5, kappa=1.0, sigma=0.8, rho=0.0)
    )
    cal: HestonCalibration[Heston] = HestonCalibration(
        pricer=perturbed, vol_surface=vol_surface, options=options
    )
    result = cal.fit()

    assert result.cost < 1e-6
    vp = cal.model.variance_process
    assert pytest.approx(vp.theta, rel=0.05) == true_vol**2
    assert pytest.approx(vp.kappa, rel=0.1) == true_kappa
    assert pytest.approx(vp.sigma, rel=0.1) == true_sigma
    assert pytest.approx(cal.model.rho, abs=0.05) == true_rho


def test_hestonj_calibration_synthetic(vol_surface: VolSurface) -> None:
    """HestonJCalibration recovers known parameters from synthetic prices."""
    true_vol = 0.3
    true_kappa = 2.0
    true_sigma = 0.5
    true_rho = -0.5
    true_jump_fraction = 0.2
    true_jump_asymmetry = 0.3
    true_pricer = OptionPricer(
        model=HestonJ.create(
            DoubleExponential,
            vol=true_vol,
            kappa=true_kappa,
            sigma=true_sigma,
            rho=true_rho,
            jump_fraction=true_jump_fraction,
            jump_asymmetry=true_jump_asymmetry,
        )
    )
    options = _synthetic_options(true_pricer, vol_surface.ref_date)
    perturbed = OptionPricer(
        model=HestonJ.create(
            DoubleExponential,
            vol=0.35,
            kappa=1.7,
            sigma=0.6,
            rho=-0.3,
            jump_fraction=0.15,
            jump_asymmetry=0.1,
        )
    )
    cal: HestonJCalibration[DoubleExponential] = HestonJCalibration(
        pricer=perturbed, vol_surface=vol_surface, options=options
    )
    result = cal.fit()

    assert result.cost < 1e-6


@pytest.mark.skip(reason="hangs, needs investigation")
def test_double_heston_calibration_synthetic(vol_surface: VolSurface) -> None:
    """DoubleHestonCalibration recovers known parameters from synthetic prices."""
    true_model = DoubleHeston(
        heston1=Heston.create(vol=0.3, kappa=3.0, sigma=0.5, rho=-0.3),
        heston2=Heston.create(vol=0.4, kappa=1.0, sigma=0.5, rho=-0.5),
    )
    true_pricer = OptionPricer(model=true_model)
    options = _synthetic_options(true_pricer, vol_surface.ref_date)
    perturbed = DoubleHeston(
        heston1=Heston.create(vol=0.35, kappa=4.0, sigma=0.6, rho=-0.2),
        heston2=Heston.create(vol=0.38, kappa=1.5, sigma=0.6, rho=-0.4),
    )
    cal: DoubleHestonCalibration[DoubleHeston] = DoubleHestonCalibration(
        pricer=OptionPricer(model=perturbed), vol_surface=vol_surface, options=options
    )
    result = cal.fit()

    assert result.cost < 2e-5


@pytest.mark.skip(reason="hangs, needs investigation")
def test_double_heston_jumps_calibration_synthetic(vol_surface: VolSurface) -> None:
    """DoubleHestonJCalibration recovers known parameters from synthetic prices."""
    true_model: DoubleHestonJ[DoubleExponential] = DoubleHestonJ(
        heston1=HestonJ.create(
            DoubleExponential,
            vol=0.3,
            kappa=3.0,
            sigma=0.5,
            rho=-0.3,
            jump_fraction=0.2,
            jump_asymmetry=0.3,
        ),
        heston2=Heston.create(vol=0.4, kappa=1.0, sigma=0.5, rho=-0.5),
    )
    true_pricer = OptionPricer(model=true_model)
    options = _synthetic_options(true_pricer, vol_surface.ref_date)
    perturbed: DoubleHestonJ[DoubleExponential] = DoubleHestonJ(
        heston1=HestonJ.create(
            DoubleExponential,
            vol=0.35,
            kappa=4.0,
            sigma=0.6,
            rho=-0.2,
            jump_fraction=0.15,
            jump_asymmetry=0.1,
        ),
        heston2=Heston.create(vol=0.38, kappa=1.5, sigma=0.6, rho=-0.4),
    )
    cal: DoubleHestonJCalibration[DoubleExponential] = DoubleHestonJCalibration(
        pricer=OptionPricer(model=perturbed), vol_surface=vol_surface, options=options
    )
    result = cal.fit()

    assert result.cost < 5e-3
