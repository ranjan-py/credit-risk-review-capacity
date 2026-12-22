"""Validate row-level queue accounting, development-only experiment dimensions and input identity."""
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from capacity import ROOT, OUT, select, measures

expected_hashes={
    'credit.lisp':'c3cb5d2223ff02075fd3bbd0593a7e26293a181d485887ea00c2063f26faf820',
    'australian.dat':'3abe5af151afa50b999a9ba21cbc884e80d80a4050b716cf88b34a2e6ecb731c',
    'Taiwan.csv':'a0f0ab49d6326671d6cd83be5c88dcf18007025fe9a53ecd699119c871176ca1'}
for name,digest in expected_hashes.items():
    assert hashlib.sha256((ROOT/'public_data'/name).read_bytes()).hexdigest()==digest
nested=pd.read_csv(OUT/'nested_cv.csv')
assert len(nested)==45 and nested.groupby(['repeat','family']).size().eq(5).all()
assert nested.n.eq(160).all() and nested.k.eq(32).all()
cal=pd.read_csv(OUT/'calibration.csv')
assert cal.groupby('model').top40_tp.nunique().eq(1).all()
queues=pd.read_csv(OUT/'external_queues.csv')
met=pd.read_csv(OUT/'external_metrics.csv')
tests=pd.read_csv(OUT/'external_paired.csv').set_index('dataset')
names=['RF','LR']
pvals={'Germany':float(pd.read_csv(OUT/'paired_tests.csv').set_index('rate').loc[20,'mcnemar_p'])}
for dataset,block in queues.groupby('dataset'):
    assert block.source_row.is_unique
    flags={}
    y=block.positive.to_numpy()
    for name in names:
        flags[name]=block[name+'_queue'].to_numpy(bool)
        actual,_=select(block[name].to_numpy(),block.source_row.to_numpy(),20)
        assert np.array_equal(actual,flags[name])
        row=met[(met.dataset==dataset)&(met.model==name)&(met.policy=='Exact quota')].iloc[0]
        assert all(np.isclose(row[col],value) for col,value in measures(y,actual).items())
    a=int(y[flags['RF']&~flags['LR']].sum())
    b=int(y[flags['LR']&~flags['RF']].sum())
    pvals[dataset]=binomtest(a,a+b).pvalue if a+b else 1.
    assert np.isclose(tests.loc[dataset,'p'],pvals[dataset])
    assert a-b==tests.loc[dataset,'difference']
ordered=sorted(pvals,key=pvals.get)
adjusted=np.minimum(1,np.maximum.accumulate([pvals[name]*(len(ordered)-i) for i,name in enumerate(ordered)]))
(OUT/'revision_checks.json').write_text(json.dumps(dict(input_sha256=expected_hashes,cohort_mcnemar_p=pvals,
    holm_across_four=dict(zip(ordered,adjusted)),outer_folds=15),indent=2))
print('Verified external input hashes, case-level queues, all primary metrics, equal-capacity counts and paired tests.')

