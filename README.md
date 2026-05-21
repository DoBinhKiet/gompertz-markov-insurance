# Continuous-Time Multi-State Actuarial Valuation

A 3-state continuous-time Markov chain model for valuing life insurance liabilities, calibrated to Vietnamese mortality data.

Built as a Linear Algebra course project demonstrating three core techniques: least squares estimation, matrix exponentials via diagonalization, and eigenvalue analysis.

## What it does

- Calibrates a Gompertz mortality model from UN life table data using the normal equations
- Constructs age-dependent generator matrices and computes transition probabilities via matrix exponentials
- Computes the Expected Present Value (EPV) of a death benefit across male, female, and combined populations
- Runs sensitivity analysis on disability parameters

## Key results

| Population | EPV ($100K benefit, age 40, r = 3%) |
|---|---|
| Female | $31,035 |
| Male | $41,830 |
| Both sexes | $36,289 |

The $10,800 pricing differential between male and female policyholders is driven by a 4× difference in Gompertz baseline mortality.

## Setup

```
pip install -r requirements.txt
```

## Run the app

```
streamlit run app.py
```

The app has two modes:
- **Simple** — answer personal questions (age, sex, health status) and see your estimated reserve
- **Advanced** — full control over Gompertz parameters, disability rates, and discount rates

## Data

Mortality data from the [UN World Population Prospects](https://population.un.org/wpp/) (2024 Revision), 2023 abridged life tables for Vietnam. Disability transition parameters assumed from actuarial literature (CMIR 12, 1991; Haberman & Pitacco, 1999).

## Authors

Do Binh Kiet, Dinh Anh Quan, Nguyen Xuan Ngoc Ka — Group 17
