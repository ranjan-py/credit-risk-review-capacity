"""Paired training resamples with a fixed test cohort and five development folds."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
from capacity import inputs, scores_for, select, measures, OUT

def main():
    x, y, prep, models, train, test = inputs()
    rng = np.random.default_rng(300)
    rows = []
    for b in range(300):
        ids = rng.integers(0, len(train), len(train))
        oob = train[np.setdiff1d(np.arange(len(train)), np.unique(ids))]
        combined = np.r_[oob, test]
        fits = scores_for(train[ids], combined, x, y, prep, models)
        for model, scores in fits.items():
            held = scores[len(oob):]
            flag, _ = select(held, test, 20)
            rows.append(dict(iteration=b, model=model, oob_n=len(oob),
                             oob_auc=roc_auc_score(y[oob], scores[:len(oob)]),
                             oob_ap=average_precision_score(y[oob], scores[:len(oob)]),
                             **measures(y[test], flag)))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'training_bootstrap.csv', index=False)
if __name__ == '__main__':
    with threadpool_limits(1):
        main()
