"""Independent queue and inference calculations. No imports from the study's programs."""
from pathlib import Path
from math import comb
import sys, hashlib, re, csv, json
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1]).resolve()
diag=out/'diagnostics'
r=out/'results'
data=root/'review'
diag.mkdir(exist_ok=True)
rates=[5,10,20,30,40]
def overlap_p(a,b,n):
    # Two-sided Fisher via integer hypergeometric weights, including ties.
    total=a+b
    ways=[comb(n,v)*comb(n,total-v) for v in range(max(0,total-n), min(total,n)+1)]
    obs=comb(n,a)*comb(n,b)
    return sum(w for w in ways if w<=obs)/sum(ways)
def exact(a,b):
    n=a+b
    return min(1.,2*sum(comb(n,j) for j in range(min(a,b)+1))/2**n)
def holm(values):
    out=[0.]*len(values)
    h=0
    for i,j in enumerate(sorted(range(len(values)),key=values.__getitem__)):
        h=max(h,values[j]*(len(values)-i))
        out[j]=min(1.,h)
    return out
def boot(y,orders,slots,n,seed):
    rng=np.random.default_rng(seed)
    groups=[np.where(y==label)[0] for label in (0,1)]
    result=np.empty((n,len(slots)),int)
    for i in range(n):
        draw=np.hstack([rng.choice(g,size=len(g),replace=True) for g in groups])
        copies=np.bincount(draw,minlength=len(y))
        # Fill fixed rankings with multiplicities, allowing a partial final tie.
        both=[]
        for order in orders:
            size=copies[order].cumsum()
            hits=(copies[order]*y[order]).cumsum()
            last=np.searchsorted(size,slots)
            both.append(hits[last]-(size[last]-slots)*y[order[last]])
        result[i]=both[0]-both[1]
    if n==10000:
        np.testing.assert_array_equal(result,pd.read_csv(r/'bootstrap_tp_delta.csv').values)
    bounds=np.sort(result,axis=0)[[n//40-1,39*n//40-1]]
    return bounds,result

g=pd.read_csv(r/'test_scores.csv').rename(columns={'bad':'positive'})
ext=pd.read_csv(r/'external_queues.csv')
ext_ref=pd.read_csv(data/'results/external_queues.csv')
legacy=pd.read_csv(data/'original/results/test_predictions.csv')
raw=pd.read_csv(data/'original/data/SouthGermanCredit.asc',sep=r'\s+')
assert raw.shape==(1000,21) and raw.isna().sum().sum()==0 and not raw.duplicated().any()
assert np.array_equal(1-raw.kredit.to_numpy()[g.source_row],g.positive)
assert np.array_equal(legacy.source_row,g.source_row)
assert np.array_equal(legacy.default,g.positive)
cut=json.loads((data/'original/results/metadata.json').read_text())['threshold']
assert np.array_equal(g.RF>=cut,legacy.predicted)
assert np.array_equal(g.LR>=.5,legacy.reference_prob>=.5)
a=(g.RF>=cut)==g.positive
b=(g.LR>=.5)==g.positive
assert (sum(a&~b),sum(b&~a))==(26,67)
old=json.loads((r/'legacy_inference/paired_comparison.json').read_text())
assert abs(exact(26,67)-old['mcnemar_exact_p'])<1e-12
rows=[];metrics=[];score_diff=[];decisions=[]
for cohort in ['Germany','Australia','Japan','Taiwan']:
    de=cohort=='Germany'
    x=g if de else ext[ext.dataset==cohort].reset_index(drop=True)
    ref=legacy.rename(columns={'probability':'RF','reference_prob':'LR','default':'positive'}) if de else ext_ref[ext_ref.dataset==cohort].reset_index(drop=True)
    assert np.array_equal(x.source_row,ref.source_row) and np.array_equal(x.positive,ref.positive)
    y=x.positive.to_numpy(int)
    ids=x.source_row.to_numpy(int)
    def order(f,key):
        scores=f[key].to_numpy()
        return np.array(sorted(range(len(y)),key=lambda i:(-scores[i],ids[i])))
    orders=[order(x,m) for m in ('RF','LR')]
    for m,o in zip(('RF','LR'),orders):
        delta=(x[m]-ref[m]).abs()
        assert np.array_equal(o,order(ref,m))
        score_diff.append([cohort,m,len(y),float(max(delta)),True])
    rs=rates if cohort in ['Germany','Taiwan'] else [20]
    slots=np.array(rs)*len(y)//100
    ci,draws=boot(y,orders,slots,10000 if de else 2000,12112026 if de else 6021)
    pd.DataFrame(draws,columns=rs).to_csv(diag/f'{cohort}_bootstrap.csv',index=False)
    for j,(rate,k) in enumerate(zip(rs,slots)):
        rf,lr=[set(o[:k]) for o in orders]
        first,second=[sum(int(y[v]) for v in ix) for ix in (rf-lr,lr-rf)]
        hits=[]
        for m,s in [('RF',rf),('LR',lr)]:
            tp=sum(int(y[v]) for v in s)
            fp=k-tp
            fn=y.sum()-tp
            hits.append(tp)
            metrics.append([cohort,rate,m,len(y),k,y.sum(),tp,fp,fn,tp/y.sum(),tp/k,fp/(len(y)-y.sum()),(5*fn+fp)/len(y)])
            if not de and rate==20:
                assert s==set(np.flatnonzero(x[m+'_queue'].values))
        if rate==20:
            decisions.extend([cohort,v,yy,p,q,int(i in rf),int(i in lr)] for i,(v,yy,p,q) in enumerate(zip(ids,y,x.RF,x.LR)))
        assert hits[0]-hits[1]==first-second
        rows.append([cohort,rate,k,*hits,len(rf&lr),first,second,first-second,*ci[:,j],overlap_p(first,second,k-len(rf&lr)) if de else np.nan,exact(first,second) if rate==20 or de else np.nan])
b=pd.DataFrame(rows,columns='dataset rate slots RF LR shared rf_only lr_only delta lo hi fisher mcnemar'.split())
b.loc[b.dataset=='Germany','holm5']=holm(b[b.dataset=='Germany'].fisher.tolist())
b.loc[b.rate==20,'holm4']=holm(b[b.rate==20].mcnemar.tolist())
b.to_csv(diag/'exact_tests.csv',index=False)
pd.DataFrame(metrics,columns='dataset rate model n k events tp fp fn recall precision fpr cost'.split()).to_csv(diag/'quota_metrics.csv',index=False)
pd.DataFrame(score_diff,columns='dataset model n max_abs_difference identical_order'.split()).to_csv(diag/'score_differences.csv',index=False)
pd.DataFrame(decisions,columns='dataset source_row positive RF LR RF_queue LR_queue'.split()).to_csv(diag/'paired_test.csv',index=False)
print(b.to_string(index=False))
