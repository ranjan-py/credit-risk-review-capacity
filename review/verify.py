"""Fail visibly if raw rows, queue accounting or replication checks diverge."""
import json
import numpy as np
import pandas as pd
from capacity import inputs, OUT, ROOT, RATES, select, measures

def main():
    _,y,_,_,tr,te=inputs()
    original=ROOT/'original/results'
    manifest=pd.read_csv(original/'split_manifest.csv').set_index('row_id')
    assert set(manifest.index[manifest.split=='test'])==set(te)
    scores=pd.read_csv(OUT/'test_scores.csv')
    oof=pd.read_csv(OUT/'oof_scores.csv')
    assert np.array_equal(scores.source_row,te) and np.array_equal(oof.source_row,tr)
    assert len(np.intersect1d(te,tr))==0
    assert np.array_equal(scores.bad,y[te]) and np.array_equal(oof.bad,y[tr])
    metrics=pd.read_csv(OUT/'policy_metrics.csv')
    tests=pd.read_csv(OUT/'paired_tests.csv').set_index('rate')
    for rate in RATES:
        for name in ('RF','LR'):
            flags,cut=select(scores[name].to_numpy(),te,rate)
            m=measures(y[te],flags)
            row=metrics[(metrics.rate==rate)&(metrics.model==name)&(metrics.policy=='test_exact_quota')].iloc[0]
            assert all(np.isclose(row[k],v) for k,v in m.items())
            assert m['k']==len(te)*rate//100
        a,b=metrics[(metrics.rate==rate)&(metrics.policy=='test_exact_quota')].to_dict('records')
        assert a['tp']-b['tp']==tests.loc[rate,'difference']
        assert np.isclose(a['cost']-b['cost'],-6*tests.loc[rate,'difference']/len(te))
    summary=pd.read_csv(OUT/'resampling_folds.csv')
    assert len(summary)==40 and summary.groupby('name').size().eq(5).all()
    assert np.allclose(summary.average_precision,summary.average_precision_archived,atol=1e-8)
    assert np.allclose(summary.roc_auc,summary.roc_auc_archived,atol=1e-8)
    boots=pd.read_csv(OUT/'training_bootstrap.csv')
    rf=boots[boots.model=='RF'].set_index('iteration')
    old=pd.read_csv(original/'bootstrap_oob.csv').set_index('iteration')
    assert len(rf)==300 and np.allclose(rf.oob_auc,old.roc_auc) and np.allclose(rf.oob_ap,old.average_precision)
    assert len(pd.read_csv(OUT/'bootstrap_tp_delta.csv'))==10000
    delta=pd.read_csv(OUT/'legacy_inference/ci_absolute_differences.csv',index_col=0)
    assert delta.to_numpy().max()<1e-8
    paired=json.loads((OUT/'legacy_inference/paired_comparison.json').read_text())
    archived=json.loads((original/'paired_comparison.json').read_text())
    assert all(np.allclose(value,archived[key]) for key,value in paired.items())
    print('Verified split, exact queues, classification costs, 40 resampling folds, 300 OOB forest results,')
    print('10,000 paired case resamples, 10 original bootstrap intervals and the original paired tests.')
if __name__=='__main__':
    main()
