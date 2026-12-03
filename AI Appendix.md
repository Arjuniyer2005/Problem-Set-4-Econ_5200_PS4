*Model and date:*
Chatgpt 6.0

*Version 1 prompt:*

[Prep] Act as an applied economist who has been asked to referee an
impact evaluation for a foundation board.

[Request] I have three identification strategies on the same question:
covariate adjustment, IV using distance to office, and RD on an
eligibility cutoff. Write Python that runs a specification curve --
every reasonable combination of covariate set, bandwidth, and sample
restriction -- and plots the resulting estimates ordered by magnitude
with their confidence intervals, annotated by which choices produced
each one.

[Iterate] numpy, pandas, statsmodels, matplotlib. Reuse my data frame
and my estimator functions from src/identification.py.

[Mechanism Check] Explain what a specification curve can establish and
what it cannot -- in particular why a curve that is mostly positive is
not evidence that the effect is positive.

[Evaluate] Looking at my curve, which single analytical choice moves
the estimate most? That is the assumption my report has to defend.


*Reply:*


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src import identification as ident

# Specifications: covariates, samples, and RD bandwidths
covariate_sets = {
    "None": [],
    "Prior earnings": ["prior"],
    "Full": ["prior", "years", "survey_score"]
}

samples = {
    "All workers": workers,
    "Prior $10k-$35k": workers[
        workers["prior"].between(10000, 35000)
    ].copy()
}

# Use the baseline RD bandwidth from Phase 2
base_h = float(rd_fit.bws.loc["h"].mean())
bandwidths = [base_h / 2, base_h, base_h * 2]

results = []

def record(method, sample_name, covariates, bandwidth, result):
    """Store an estimate and its 95% confidence interval."""
    est = result["estimate"]

    if method == "RD":
        low = result["ci_low"]
        high = result["ci_high"]
    else:
        low = est - 1.96 * result["se"]
        high = est + 1.96 * result["se"]

    results.append({
        "Method": method,
        "Sample": sample_name,
        "Covariates": covariates,
        "Bandwidth": bandwidth,
        "Estimate": est,
        "Lower": low,
        "Upper": high
    })


# 1. OLS and IV: vary covariates and sample restrictions
for sample_name, sample in samples.items():
    for cov_name, covs in covariate_sets.items():

        ols = ident.estimate(
            sample, "ols", "earnings", "enrolled",
            covariates=covs
        )

        record("OLS", sample_name, cov_name, np.nan, ols)

        iv = ident.estimate(
            sample, "iv", "earnings", "enrolled",
            covariates=covs,
            instrument="distance"
        )

        record("IV", sample_name, cov_name, np.nan, iv)


# 2. Fuzzy RD: vary bandwidth and sample restrictions
for sample_name, sample in samples.items():
    for h in bandwidths:

        rd = ident.estimate(
            sample, "rd", "earnings", "enrolled",
            running="running",
            bandwidth=h
        )

        record("RD", sample_name, "Local linear", h, rd)


curve = pd.DataFrame(results)

# 3. Plot the specification curve, ordered by estimate
fig, axes = plt.subplots(3, 1, figsize=(12, 13))

for ax, method in zip(axes, ["OLS", "IV", "RD"]):
    subset = (
        curve[curve["Method"] == method]
        .sort_values("Estimate")
        .reset_index(drop=True)
    )

    positions = np.arange(len(subset))

    errors = np.vstack([
        subset["Estimate"] - subset["Lower"],
        subset["Upper"] - subset["Estimate"]
    ])

    ax.errorbar(
        positions, subset["Estimate"],
        yerr=errors, fmt="o", capsize=3
    )

    ax.axhline(0, color="black", linestyle="--", alpha=0.5)

    labels = []
    for _, row in subset.iterrows():
        if method == "RD":
            label = f"{row['Sample']} | h={row['Bandwidth']:.0f}"
        else:
            label = f"{row['Sample']} | {row['Covariates']}"
        labels.append(label)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_title(f"{method} specification curve")
    ax.set_ylabel("Estimated earnings effect ($)")
    ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.show()


# 4. Identify the largest sensitivity within each method
sensitivity = []

# Covariate sensitivity, holding sample fixed
for (method, sample), group in curve[
    curve["Method"].isin(["OLS", "IV"])
].groupby(["Method", "Sample"]):

    sensitivity.append({
        "Method": method,
        "Choice": "Covariate set",
        "Held fixed": sample,
        "Range": group["Estimate"].max() - group["Estimate"].min()
    })

# Sample sensitivity, holding covariates or bandwidth fixed
for (method, covs, bandwidth), group in curve.assign(
    Bandwidth=curve["Bandwidth"].fillna(-1)
).groupby(["Method", "Covariates", "Bandwidth"]):

    sensitivity.append({
        "Method": method,
        "Choice": "Sample restriction",
        "Held fixed": f"{covs}, h={bandwidth:.0f}",
        "Range": group["Estimate"].max() - group["Estimate"].min()
    })

# Bandwidth sensitivity, holding sample fixed
for sample, group in curve[
    curve["Method"] == "RD"
].groupby("Sample"):

    sensitivity.append({
        "Method": "RD",
        "Choice": "RD bandwidth",
        "Held fixed": sample,
        "Range": group["Estimate"].max() - group["Estimate"].min()
    })

sensitivity = pd.DataFrame(sensitivity)
sensitivity = sensitivity.sort_values("Range", ascending=False)

print("\nSPECIFICATION SENSITIVITY")
print(sensitivity.round(2).to_string(index=False))

print("\nLARGEST OBSERVED CHANGE")
print(sensitivity.iloc[0].to_string())

print("\nALL ESTIMATES")
print(curve.round(2).to_string(index=False))


*Version 2 prompt:*

[Prep] Act as an applied economist reviewing an impact evaluation for a foundation board.

[Request] Revise your previous specification-curve analysis for my ECON 5200 PS4 simulation. My DataFrame is `workers`, containing 12,000 observations. The outcome is `earnings`, treatment is `enrolled`, instrument is `distance`, and the RD running variable is `running` (positive values indicate eligibility).

[Iterate] Reuse the estimator functions in `src/identification.py` rather than writing new estimators. Compare three covariate sets (none, prior earnings, full controls), reasonable sample restrictions, and RD bandwidths at 0.5×, 1×, and 2× the baseline.

[Mechanism Check] Plot separate specification curves for OLS, IV, and fuzzy RD, with confidence intervals and labels identifying each analytical choice. Evaluate sensitivity within each method because the methods estimate effects for different populations.

[Evaluate] Run the analysis, identify which single choice moves the IV estimate most, and assess whether IV remains the most defensible design. Explain what the curve can and cannot establish about causality.

*Reply:*


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src import identification as ident

# 1. Analytical choices
covariate_sets = {
    "None": [],
    "Prior earnings": ["prior"],
    "Full": ["prior", "years", "survey_score"]
}

samples = {
    "All workers": workers,
    "Prior $10k-$35k": workers[
        workers["prior"].between(10000, 35000)
    ].copy()
}

# Use a pre-treatment characteristic for RD sample sensitivity
rd_samples = {
    "All workers": workers,
    "Experience >= median": workers[
        workers["years"] >= workers["years"].median()
    ].copy()
}

base_h = float(rd_fit.bws.loc["h"].mean())
bandwidths = {
    "Half": base_h / 2,
    "Baseline": base_h,
    "Double": base_h * 2
}

rows = []

def add_result(method, sample, covariates, bandwidth, fit):
    """Save estimate and confidence interval."""
    estimate = fit["estimate"]

    if method == "RD":
        lower = fit["ci_low"]
        upper = fit["ci_high"]
    else:
        lower = estimate - 1.96 * fit["se"]
        upper = estimate + 1.96 * fit["se"]

    rows.append({
        "Method": method,
        "Sample": sample,
        "Covariates": covariates,
        "Bandwidth": bandwidth,
        "Estimate": estimate,
        "Lower": lower,
        "Upper": upper
    })


# 2. OLS and IV specifications
for sample_name, sample in samples.items():
    for cov_name, covs in covariate_sets.items():

        for method in ["ols", "iv"]:
            kwargs = {"covariates": covs}

            if method == "iv":
                kwargs["instrument"] = "distance"

            fit = ident.estimate(
                sample, method, "earnings", "enrolled",
                **kwargs
            )

            add_result(
                method.upper(), sample_name,
                cov_name, "N/A", fit
            )


# 3. Fuzzy RD specifications
for sample_name, sample in rd_samples.items():
    for bw_name, h in bandwidths.items():

        fit = ident.estimate(
            sample, "rd", "earnings", "enrolled",
            running="running",
            bandwidth=h
        )

        add_result(
            "RD", sample_name, "Local linear",
            bw_name, fit
        )

curve = pd.DataFrame(rows)

# 4. Plot estimates ordered by magnitude
fig, axes = plt.subplots(
    3, 1, figsize=(12, 13), constrained_layout=True
)

for ax, method in zip(axes, ["OLS", "IV", "RD"]):
    subset = (
        curve[curve["Method"] == method]
        .sort_values("Estimate")
        .reset_index(drop=True)
    )

    x = np.arange(len(subset))
    estimates = subset["Estimate"].to_numpy()

    errors = np.vstack([
        estimates - subset["Lower"].to_numpy(),
        subset["Upper"].to_numpy() - estimates
    ])

    labels = [
        f"{r['Sample']} | " +
        (r["Bandwidth"] if method == "RD"
         else r["Covariates"])
        for _, r in subset.iterrows()
    ]

    ax.errorbar(
        x, estimates, yerr=errors,
        fmt="o", capsize=4
    )
    ax.axhline(0, color="gray", linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(
        labels, rotation=40, ha="right", fontsize=8
    )
    ax.set_title(f"{method} specification curve")
    ax.set_ylabel("Estimated earnings effect ($)")
    ax.grid(axis="y", alpha=0.2)

plt.show()


# 5. Compare one analytical choice at a time
sensitivity = []

# Covariate sensitivity: hold sample fixed
for (method, sample), group in curve[
    curve["Method"].isin(["OLS", "IV"])
].groupby(["Method", "Sample"]):

    sensitivity.append({
        "Method": method,
        "Choice": "Covariate set",
        "Held fixed": sample,
        "Change": group["Estimate"].max()
                  - group["Estimate"].min()
    })

# Sample sensitivity: hold covariates/bandwidth fixed
for (method, covs, bw), group in curve.groupby(
    ["Method", "Covariates", "Bandwidth"]
):
    if group["Sample"].nunique() < 2:
        continue

    sensitivity.append({
        "Method": method,
        "Choice": "Sample restriction",
        "Held fixed": f"{covs}, {bw}",
        "Change": group["Estimate"].max()
                  - group["Estimate"].min()
    })

# Bandwidth sensitivity: hold RD sample fixed
for sample, group in curve[
    curve["Method"] == "RD"
].groupby("Sample"):

    sensitivity.append({
        "Method": "RD",
        "Choice": "RD bandwidth",
        "Held fixed": sample,
        "Change": group["Estimate"].max()
                  - group["Estimate"].min()
    })

sensitivity = pd.DataFrame(sensitivity)

print("\nALL SPECIFICATIONS")
print(curve.round(2).to_string(index=False))

print("\nSENSITIVITY RANKING")
print(
    sensitivity.sort_values("Change", ascending=False)
    .round(2).to_string(index=False)
)

# 6. Identify the biggest change in our preferred design
iv_sensitivity = (
    sensitivity[sensitivity["Method"] == "IV"]
    .sort_values("Change", ascending=False)
)

winner = iv_sensitivity.iloc[0]

print("\nMOST SENSITIVE IV CHOICE")
print("Choice:", winner["Choice"])
print("Held fixed:", winner["Held fixed"])
print(f"Change: ${winner['Change']:,.2f}")
