# Fertility and Depression Analysis

Multi-source analysis of U.S. birth rates and individual depression scores using NHANES, SCF, and CDC data.

## Overview
Ingests and cleans NHANES cycles (1999–2021) into MongoDB, applies survey weights, bridges changing survey metrics across cycles, and joins age-group features to CDC fertility rates. Trains XGBoost models with SHAP for both aggregate birth rates and individual depression scores.

## Key Technical Work
- MongoDB aggregation pipelines for survey-weighted averages (including 2019 pre-pandemic weights)
- Metric bridging across cycles: quadratic scaling for MET activity, testosterone unit/adjustment, alcohol frequency mapping, and mean of DPQ items for depression
- Age-group fertility modeling with stratified train/test split
- Individual-level depression model with derived sleep duration and one-hot marital status
- XGBoost + SHAP on both targets

## Structure
- `download_nhanes.py` — downloads selected NHANES XPT files
- `upload_nhanes.py` — merges cycles, cleans metrics, and loads into MongoDB
- `API.py` — weighted average and data access helpers
- `XGB_Regressor_Fertility.py` — age-group birth rate model
- `XGB_Depression.py` — individual depression model
- `CreateDB.py` — optional collection/index setup

## Data Sources
- NHANES (CDC)
- Survey of Consumer Finances (SCF)
- CDC Wonder birth rates

## Results
- Fertility: housing ownership and female college graduation were the strongest features; test performance was weaker than a prior-year baseline
- Depression: individual-level predictors with SHAP summary; limited by low counts at high scores

## Limitations
Fertility model overfit and underperformed a simple baseline. Depression analysis is constrained by sparse high scores. Several survey metrics changed across cycles and required manual bridging.
