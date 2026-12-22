"""Re-execute the original holdout bootstrap and paired test code from the archive."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from capacity import ROOT, OUT


def main():
    source = (ROOT/'original/code/analysis.py').read_text()
    out = OUT/'legacy_inference'
    out.mkdir(parents=True,exist_ok=True)
    scores = pd.read_csv(ROOT/'original/results/test_predictions.csv')
    # Audit the original inference from its actual score file, preserving the archived floats.
    env = dict(globals(),R=out, ytest=scores.default.to_numpy(),p=scores.probability.to_numpy(),
               q=scores.reference_prob.to_numpy(),threshold=json.loads(
                   (ROOT/'original/results/metadata.json').read_text())['threshold'])
    definition = source[source.index('def metrics('):source.index('folds=list(')]
    block = source[source.index('# Fixed fitted model uncertainty'):source.index('groups=[]')]
    # Call the identical deterministic metric function once per sample rather than once per key.
    block = block.replace('[metrics(ytest[ix],p[ix],threshold)[k] for k in keys]',
                          'vector(ytest[ix],p[ix])').replace(
        '[metrics(np.delete(ytest,j),np.delete(p,j),threshold)[k] for k in keys]',
        'vector(np.delete(ytest,j),np.delete(p,j))')
    helper = 'def vector(y,p):\n    vals=metrics(y,p,threshold)\n    return [vals[k] for k in keys]\n'
    exec(compile(definition+'\n'+helper+'\n'+block,'original/code/analysis.py','exec'),env)
    old = pd.read_csv(ROOT/'original/results/test_bootstrap_ci.csv').set_index('metric')
    new = pd.read_csv(out/'test_bootstrap_ci.csv').set_index('metric')
    differences = (new-old).abs()
    differences.to_csv(out/'ci_absolute_differences.csv')
    print('Maximum differences by column:',differences.max().to_dict())
    print((out/'paired_comparison.json').read_text())

if __name__ == '__main__':
    main()
