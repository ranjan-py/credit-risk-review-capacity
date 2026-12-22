# Credit Risk Model Performance and Error Analysis

This folder preserves the November 2026 German analysis, its notebook, source data, coding documentation, saved outputs and figures. The later fixed-capacity experiments are documented in the [project README](../../README.md).

## Review the results

Work from this directory (review/original) so the notebook can read its data and saved results. Use a separate Python 3.12 environment for the historical dependencies.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt jupyterlab ipykernel
    python -m jupyter lab Credit_Risk_Reproducibility.ipynb

The notebook checks the source checksum and held-out identifiers, selects the decision threshold from the 181 saved development candidates, and recalculates every confusion count and summary measure for the four rows of results/test_metrics.csv. It also independently refits the final random forest and logistic reference using the archived preprocessing and estimator settings. The December 11 refit used scikit-learn 1.9.1. All 200 forest scores agreed to machine precision. The maximum absolute difference for logistic regression was below 0.00000032, and its AUC and average precision matched. The numerical requirements file lists the original versions so reviewers can regenerate the November experiments.

## Rerun the original analysis

After installing the historical dependencies, run the following command in a fresh copy of this folder.

    python code/analysis.py

This script rewrites results/ and figures/. It includes 800 leave-one-out fits, 300 training bootstrap refits, 5,000 held-out bootstrap resamples and 3,000 paired comparison resamples. The December checks covered the final-model refits, held-out metrics and interval calculations. The full November development search was not repeated.

The original forest threshold of 0.210 was tuned on development predictions with a missed bad credit cost of five units and a false alarm cost of one unit. The archived logistic reference uses 0.5. For the fixed-capacity study, the models instead rank the same applicants and each queue uses the same number of slots.

## Data attribution

South German Credit (2019), UCI Machine Learning Repository, contributed by Ulrike Grömping. The source records and coding files are reproduced as supplied. The original analysis derives a binary adverse-outcome label and additional features at run time.

https://doi.org/10.24432/C5X89F
https://creativecommons.org/licenses/by/4.0/

See also Ulrike Grömping (2019), South German Credit Data: Correcting a Widely Used Data Set, Report 04/2019, Beuth Hochschule für Technik Berlin.
