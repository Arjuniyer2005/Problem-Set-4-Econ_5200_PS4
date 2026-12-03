# Problem-Set-4-Econ_5200_PS4
# ECON 5200 — Problem Set 4: Three Designs, One Question

## Project Overview

This project evaluates whether a nonprofit's job-placement programme increases participants' earnings two years after enrolment. Using simulated data for 12,000 workers across 40 programme offices, I compare three causal identification strategies:

- **Selection on Observables (OLS):** Adjusts for prior earnings, experience, and survey scores.
- **Instrumental Variables (IV):** Uses distance to the nearest programme office as an instrument for enrolment.
- **Fuzzy Regression Discontinuity (RD):** Uses an eligibility cutoff of $21,000 in prior-year earnings.

The simulation includes unobserved motivation, selection into the programme, and shared office-level earnings shocks. Because the data are simulated, the true treatment effects are known.

## Main Findings

| Measure | Result |
|---|---:|
| Naive earnings difference | -$7,442.64 |
| Adjusted OLS estimate | +$1,567.75 |
| IV estimate | +$194.10 |
| True effect for distance compliers | +$848.39 |

IV is my preferred identification strategy because distance is randomly assigned in the simulation and affects earnings only through programme participation.

However, the IV estimate is imprecise, and its office-clustered 95% confidence interval includes zero. The evidence is therefore insufficient to establish a positive programme effect.

The specification-curve analysis also examines sensitivity to covariate selection, sample restrictions, and RD bandwidths.

## Repository Structure

- `Econ_5200_PS4.ipynb` — Main analysis, visualizations, diagnostics, and board memo.
- `src/identification.py` — Reusable OLS, IV, and fuzzy RD estimators with validation tests.
- `ai-appendix.md` — AI prompts, responses, revisions, and documentation.
- `README.md` — Project overview and reproducibility instructions.

## Reproducing the Analysis

1. Open `Econ_5200_PS4.ipynb` in Google Colab.
2. Keep the `src/identification.py` module in the project directory.
3. Install the required packages: `numpy`, `pandas`, `matplotlib`, `statsmodels`, `scipy`, `linearmodels`, `rdrobust`, and `rddensity`.
4. Run the notebook from top to bottom.

The simulation uses random seed 42 for reproducibility.

## Conclusion

The project demonstrates why a raw comparison between programme participants and non-participants cannot establish causality. Although IV is the most defensible strategy in this simulated setting, the estimated effect remains uncertain. A credible evaluation requires both an appropriate identification strategy and a clear defense of its underlying assumptions.
