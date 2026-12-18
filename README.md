# Predicting car insurance claim frequency: Poisson model vs machine learning

Can a model predict how often drivers make claims, and does a machine learning model beat the Poisson model insurers traditionally use?

## Data

678,013 French car insurance policies from the French Motor Third-Party Liability Claims dataset (`freMTPL2freq`, OpenML id 41214). The notebook downloads it automatically.

## Background

The dataset and the Poisson-vs-gradient-boosting comparison follow the scikit-learn example ["Poisson regression and non-normal loss"](https://scikit-learn.org/stable/auto_examples/linear_model/plot_poisson_regression_non_normal_loss.html), which I used to learn the methods. What I added myself:

- a Poisson probability check to decide which claim counts to cap, and capping Exposure at 1 year
- investigating why the Poisson model's age coefficient came out positive, and testing whether BonusMalus explains it
- a "lazy guess" benchmark to show how much each model actually improves on knowing nothing

## What the notebook does

1. Explores claim rates by driver age
2. Cleans impossible values: Exposure capped at 1 year (1,224 policies), and ClaimNb capped at 4 (9 policies), based on a Poisson probability check
3. Fits a Poisson model and a gradient boosting model (scikit-learn) on 75% of the policies
4. Compares both on the remaining 25% against a "lazy guess" benchmark, using mean Poisson deviance

## Results

| Model | Mean Poisson deviance (lower is better) | Improvement on lazy guess |
|---|---|---|
| Lazy guess | 0.6219 | – |
| Poisson model | 0.6019 | 3.2% |
| Gradient boosting | 0.5703 | 8.3% |

- 18-year-olds claim about 3 times as often as drivers aged 30 and over
- Gradient boosting's improvement is about 2.5 times the Poisson model's
- The Poisson model's age coefficient flips sign when BonusMalus (the no-claims score) is removed, showing how overlapping features affect coefficients

## How to run

```
pip install pandas scikit-learn matplotlib jupyter
jupyter notebook Insurance_claims_frequency_model.ipynb
```
