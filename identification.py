"""Three identification strategies behind one interface (ECON 5200 PS4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
from rdrobust import rdrobust


# your estimator for selection on observables
def adjust_effect(df, outcome, treatment, covariates):
    """Estimate the effect using covariate-adjusted OLS."""
    formula = f"{outcome} ~ {treatment}"

    if covariates:
        formula += " + " + " + ".join(covariates)

    fit = smf.ols(formula, data=df).fit()

    return {
        "estimate": float(fit.params[treatment]),
        "se": float(fit.bse[treatment]),
        "n": int(fit.nobs)
    }


# your IV estimator (distance as the instrument)
def iv_effect(df, outcome, treatment, instrument, covariates):
    """Estimate the complier effect using instrumental variables."""
    formula = f"{outcome} ~ 1"

    if covariates:
        formula += " + " + " + ".join(covariates)

    formula += f" + [{treatment} ~ {instrument}]"

    fit = IV2SLS.from_formula(formula, data=df).fit(
        cov_type="robust"
    )

    return {
        "estimate": float(fit.params[treatment]),
        "se": float(fit.std_errors[treatment]),
        "n": int(fit.nobs)
    }


# your fuzzy RD estimator (the eligibility cutoff)
def rd_effect(df, outcome, treatment, running, bandwidth=None):
    """Estimate the fuzzy RD effect at a zero-centered cutoff."""
    kwargs = {}

    if bandwidth is not None:
        kwargs["h"] = bandwidth

    fit = rdrobust(
        y=df[outcome],
        x=df[running],
        c=0,
        fuzzy=df[treatment],
        **kwargs
    )

    return {
        "estimate": float(fit.coef.iloc[0, 0]),
        "se": float(fit.se.iloc[2, 0]),
        "ci_low": float(fit.ci.iloc[2, 0]),
        "ci_high": float(fit.ci.iloc[2, 1]),
        "n": len(df)
    }


# Shared interface for all three estimators
def estimate(df, method, outcome, treatment, covariates=None,
             instrument=None, running=None, bandwidth=None):
    """Run OLS, IV, or fuzzy RD through one interface."""
    covariates = covariates or []

    if method == "ols":
        return adjust_effect(
            df, outcome, treatment, covariates
        )

    elif method == "iv":
        if instrument is None:
            raise ValueError("IV requires an instrument.")

        return iv_effect(
            df, outcome, treatment, instrument, covariates
        )

    elif method == "rd":
        if running is None:
            raise ValueError("RD requires a running variable.")

        return rd_effect(
            df, outcome, treatment, running, bandwidth
        )

    else:
        raise ValueError(f"Unknown method: {method}")


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 12000

    # Test 1: OLS recovers the average treatment effect
    x = rng.normal(size=n)
    d = rng.binomial(1, 0.5, n)
    y = 3 + 1.5*d + 0.8*x + rng.normal(size=n)

    df = pd.DataFrame({
        "y": y,
        "d": d,
        "x": x
    })

    ols = estimate(
        df, "ols", "y", "d", covariates=["x"]
    )

    true_ate = 1.5

    assert abs(ols["estimate"] - true_ate) < 0.15
    print("OLS test passed:", round(ols["estimate"], 3))

    # Test 2: IV recovers the effect for compliers
    z = rng.binomial(1, 0.5, n)
    u = rng.uniform(size=n)

    d = (u < 0.2 + 0.6*z).astype(int)
    effects = 1 + 0.5*u

    y = 2 + u + effects*d + rng.normal(size=n)

    df = pd.DataFrame({
        "y": y,
        "d": d,
        "z": z
    })

    iv = estimate(
        df, "iv", "y", "d", instrument="z"
    )

    compliers = (u >= 0.2) & (u < 0.8)
    true_late = effects[compliers].mean()

    assert abs(iv["estimate"] - true_late) < 0.2
    print("IV test passed:", round(iv["estimate"], 3))

    # Test 3: Fuzzy RD recovers the effect at the cutoff
    x = rng.uniform(-1, 1, n)
    eligible = (x >= 0).astype(int)
    u = rng.uniform(size=n)

    d = (u < 0.2 + 0.6*eligible).astype(int)
    true_cutoff = 1.2

    y = (
        2 + 0.8*x + true_cutoff*d
        + rng.normal(0, 0.7, n)
    )

    df = pd.DataFrame({
        "y": y,
        "d": d,
        "x": x
    })

    rd = estimate(
        df, "rd", "y", "d", running="x"
    )

    assert abs(rd["estimate"] - true_cutoff) < 0.4
    print("RD test passed:", round(rd["estimate"], 3))

    print("\nAll three estimator tests passed.")
