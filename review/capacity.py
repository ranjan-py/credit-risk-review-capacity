"""Reproduce the paired, equal-capacity extension from the public raw data."""
from pathlib import Path
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binomtest, fisher_exact
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
RATES = (5, 10, 20, 30, 40)
PRIMARY = 20
MODEL_NAMES = ('RF', 'LR')
SEED = 42
DATA_HASH = '5f363343f356ca38a0236baab849e472846399b2176ccc5bd686483dd8a7562f'


def inputs():
    source = ROOT / 'original/data/SouthGermanCredit.asc'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == DATA_HASH
    raw = pd.read_csv(source, sep=r'\s+')
    y = (1 - raw.kredit).to_numpy(int)
    x = raw.drop(columns=['kredit', 'famges', 'gastarb', 'alter']).copy()
    x['log_amount'] = np.log1p(x.hoehe)
    x['log_duration'] = np.log1p(x.laufzeit)
    x['adverse_history'] = x.moral.isin([0, 1]).astype(float)
    x['short_employment'] = (x.beszeit <= 2).astype(float)
    x['high_installment'] = (x.rate == 1).astype(float)
    x['burden_employment'] = x.high_installment * x.short_employment
    x['burden_duration'] = x.high_installment * x.log_duration
    numeric = ['hoehe', 'laufzeit', *x.columns[-7:]]
    categorical = [col for col in x if col not in numeric]
    x[categorical] = x[categorical].astype(str)
    prep = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numeric),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'),
                              OneHotEncoder(handle_unknown='ignore', sparse_output=False)), categorical)])
    models = {'RF': RandomForestClassifier(n_estimators=250, min_samples_leaf=5,
                                            max_features='sqrt', n_jobs=1, random_state=SEED),
              'LR': LogisticRegression(C=1, max_iter=2000, random_state=SEED)}
    train, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
    return x, y, prep, models, train, test


def ranked(scores, row_ids):
    return np.lexsort((np.arange(len(scores)), row_ids, -scores))


def select(scores, row_ids, rate):
    order = ranked(scores, row_ids)
    k = int(len(scores) * rate // 100)
    selected = np.zeros(len(scores), dtype=bool)
    selected[order[:k]] = True
    return selected, float(scores[order[k-1]])


def measures(y, selected):
    tp = int(y[selected].sum())
    fp = int(selected.sum()) - tp
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return dict(k=tp+fp, tp=tp, fp=fp, fn=fn, tn=tn, recall=tp/(tp+fn),
                precision=tp/(tp+fp), fpr=fp/(fp+tn), cost=(5*fn+fp)/len(y))


def scores_for(train, target, x, y, prep, models):
    return {name: make_pipeline(clone(prep), clone(model)).fit(x.iloc[train], y[train])
            .predict_proba(x.iloc[target])[:, 1] for name, model in models.items()}


def bootstrap(scores, test, y):
    rng = np.random.default_rng(12112026)
    groups = [np.flatnonzero(y == i) for i in (0, 1)]
    deltas = np.zeros((10000, len(RATES)), dtype=int)
    slots = np.array(RATES)*len(y)//100
    for b in range(len(deltas)):
        ix = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        counts = [np.cumsum(y[ix][ranked(scores[m][ix], test[ix])])[slots-1] for m in MODEL_NAMES]
        deltas[b] = counts[0] - counts[1]
    pd.DataFrame(deltas, columns=RATES).to_csv(OUT/'bootstrap_tp_delta.csv', index=False)
    return deltas


def main():
    OUT.mkdir(exist_ok=True)
    x, y, prep, models, train, test = inputs()
    truth = y[test]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = {m: np.empty(len(train)) for m in MODEL_NAMES}
    fold = np.zeros(len(train), int)
    for i, (a, b) in enumerate(cv.split(x.iloc[train], y[train]), 1):
        fold[b] = i
        for m, p in scores_for(train[a], train[b], x, y, prep, models).items():
            oof[m][b] = p
    scores = scores_for(train, test, x, y, prep, models)
    saved = pd.read_csv(ROOT/'original/results/test_predictions.csv')
    assert np.array_equal(saved.source_row, test) and np.array_equal(saved.default, truth)
    checks = []
    for m, col in zip(MODEL_NAMES, ['probability', 'reference_prob']):
        diff = float(np.max(np.abs(scores[m]-saved[col])))
        assert diff < 1e-5 and np.array_equal(ranked(scores[m],test),ranked(saved[col].to_numpy(),test))
        checks.append(dict(model=m, original_max_abs_score_difference=diff,
                           auc=roc_auc_score(truth,scores[m]), ap=average_precision_score(truth,scores[m])))
    pd.DataFrame(checks).to_csv(OUT/'refit_check.csv',index=False)
    pd.DataFrame(dict(source_row=train, bad=y[train], fold=fold, **oof)).to_csv(OUT/'oof_scores.csv',index=False)
    pd.DataFrame(dict(source_row=test, bad=truth, **scores)).to_csv(OUT/'test_scores.csv',index=False)
    deltas = bootstrap(scores, test, truth)
    comparison, metrics, intervals = [], [], []
    for j, rate in enumerate(RATES):
        flags = {}
        for m in MODEL_NAMES:
            dev, cut = select(oof[m], train, rate)
            flags[m], batch_cut = select(scores[m], test, rate)
            for label, yy, decision, applied in [
                    ('development_oof',y[train],dev,cut),
                    ('test_exact_quota',truth,flags[m],batch_cut),
                    ('test_locked_oof_cut',truth,scores[m]>=cut,cut)]:
                metrics.append(dict(model=m,rate=rate,policy=label,cutpoint=applied,**measures(yy,decision)))
        rf, lr = flags.values()
        only_rf = int(truth[rf & ~lr].sum())
        only_lr = int(truth[lr & ~rf].sum())
        n = only_rf + only_lr
        pval = binomtest(only_rf, n, .5).pvalue if n else 1.
        exclusive = int((rf & ~lr).sum())
        exchange_p = fisher_exact([[only_rf, exclusive-only_rf],[only_lr, exclusive-only_lr]]).pvalue if exclusive else 1.0
        comparison.append(dict(rate=rate, both=int((rf & lr).sum()), rf_only_bad=only_rf,
                               lr_only_bad=only_lr, difference=only_rf-only_lr, mcnemar_p=pval, exact_p=exchange_p))
        factors = dict(tp=1, recall=1/sum(truth), precision=1/sum(rf),
                       fpr=-1/sum(1-truth),cost=-6/len(truth))
        for metric, scale in factors.items():
            lo, hi = np.quantile(deltas[:,j]*scale,[.025,.975],method='inverted_cdf')
            intervals.append(dict(rate=rate,metric=metric,estimate=(only_rf-only_lr)*scale,lo=lo,hi=hi))
    table = pd.DataFrame(comparison)
    order = table.exact_p.to_numpy().argsort()
    table.loc[order,'holm_p'] = np.minimum(1,np.maximum.accumulate(table.exact_p.to_numpy()[order] *
                                                                   np.arange(len(order),0,-1)))
    table.to_csv(OUT/'paired_tests.csv',index=False)
    pd.DataFrame(metrics).to_csv(OUT/'policy_metrics.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'paired_intervals.csv',index=False)
    (OUT/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),
        numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__,
        bootstrap_seed=12112026, bootstrap_replicates=10000, primary_capacity_percent=PRIMARY),indent=2))
    print(table.to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
