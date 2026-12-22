"""Compare fresh estimates with the normalized printed rows of main_v01, Tables 1 to 10."""
import sys, json, re, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1]).resolve()
d=out/'diagnostics'
r=out/'results'
ref=json.loads((root/'reference/manuscript_rows.json').read_text())
vals=[]
def check(t,i,cells):
    line=ref[t-1][i]
    numbers=re.findall(r'[+-]?\d+(?:\.\d+)?',line)
    fields,values=zip(*cells)
    numbers=numbers[-len(values):]
    assert len(numbers)==len(values)
    for label,actual,printed in zip(fields,values,numbers):
        places=len(printed.split('.')[1]) if '.' in printed else 0
        eps=(.5*10**(-places)+1e-11) if places else 1e-10
        vals.append([t,i+1,label,printed,float(actual),abs(float(printed)-actual)<=eps])
def cells(labels,nums):
    return list(zip(labels.split(),nums,strict=True))
metrics=pd.read_csv(d/'quota_metrics.csv')
x=pd.read_csv(d/'exact_tests.csv')
g=metrics.query("dataset=='Germany' and rate==20")
z=x.query("dataset=='Germany' and rate==20").iloc[0]
for i,(m,scale) in enumerate([('tp',1),('fp',-1),('fn',-1),('recall',100/60),('precision',100/40),('fpr',-100/140),('cost',-6/200)]):
    a,b=g[m].values*(100 if i in (3,4,5) else 1)
    check(1,i,cells('RF LR delta lo hi',[a,b,a-b,*sorted([z.lo*scale,z.hi*scale])]))
cal=pd.read_csv(r/'calibration.csv')
for i,row in cal.iterrows():
    assert ref[1][i].startswith(row.model+' '+row.method) and ref[2][i].startswith(row.model+' '+row.method)
    for t,labels in [(2,'brier ece5 ece10 ece15 intercept slope'),(3,'threshold k tp fp fn cost')]:
        check(t,i,cells(labels,[row[s] for s in labels.split()]))
for i,row in enumerate(x[x.dataset=='Germany'].itertuples()):
    check(4,i,cells('capacity slots RF LR shared fisher holm5',[row.rate,row.slots,row.RF,row.LR,row.shared,row.fisher,row.holm5]))
dev=pd.read_csv(r/'oof_scores.csv')
for i,m in enumerate(['RF','LR']):
    ap=np.mean([average_precision_score(a.bad,a[m]) for _,a in dev.groupby('fold')])
    hits=dev.sort_values([m,'source_row'],ascending=[False,True]).head(160).bad.sum()
    check(5,i,cells('AP tp',[ap,hits]))
res=pd.read_csv(r/'resampling_summary.csv').set_index('name')
for i,name in enumerate(['RandomOver','RandomUnder','SMOTE','ADASYN','Tomek','SMOTEENN','SMOTETomek','SMOTENC'],2):
    check(5,i,cells('AP tp',[res.loc[name,'mean_ap'],res.loc[name,'tp']]))
nested=pd.read_csv(r/'nested_cv.csv')
for i,m in enumerate(['RF','LR','Selected']):
    a=nested[nested.family==m]
    check(6,i,cells('R1 R2 R3 AP quota_cost tuned_cost',[*a.groupby('repeat').tp.sum().tolist(),a.outer_ap.mean(),a.cost.mean(),a.cutoff_cost.mean()]))
tw=pd.read_csv(out/'appendix/taiwan_capacity.csv')
for i,row in enumerate(x[x.dataset=='Taiwan'].itertuples()):
    nums=[row.rate,row.slots,row.shared,row.RF,row.LR,row.delta,row.lo,row.hi]
    np.testing.assert_array_equal(tw.iloc[i].values,nums)
    check(7,i,cells('budget reviews shared RF LR delta lo hi',nums))
for i,a in enumerate(metrics[metrics.rate==20].itertuples()):
    assert ref[7][i].startswith(a.dataset+' '+a.model)
    check(8,i,cells('slots tp events recall_pct precision_pct fpr_pct cost',[a.k,a.tp,a.events,100*a.recall,100*a.precision,100*a.fpr,a.cost]))
for i,a in enumerate(x[x.rate==20].itertuples()):
    assert ref[8][i].startswith(a.dataset)
    check(9,i,cells('n delta lo hi McNemar',[metrics[metrics.dataset==a.dataset].n.iloc[0],a.delta,a.lo,a.hi,a.mcnemar]))
assert abs(x.query("dataset=='Taiwan' and rate==20").holm4.iloc[0]-.0529)<.00005
pair=pd.read_csv(d/'paired_test.csv')
raw=pd.read_csv(root/'review/original/data/SouthGermanCredit.asc',sep=r'\s+')
tw=pd.read_csv(root/'review/public_data/Taiwan.csv')
for i,(ds,where) in enumerate([('Germany',raw.alter<30),('Germany',raw.alter>=30),('Germany',raw.gastarb==1),('Taiwan',tw.SEX==2),('Taiwan',tw.SEX==1),('Taiwan',tw.AGE<30),('Taiwan',tw.AGE>=30)]):
    a=pair[(pair.dataset==ds)&pair.source_row.isin(np.flatnonzero(where))]
    numbers=[len(a),a.positive.sum()]
    for sub in [a,a[a.positive==1],a[a.positive==0]]:
        numbers.extend([100*sub[m+'_queue'].mean() for m in ('RF','LR')])
    check(10,i,cells('n events ref_RF ref_LR recall_RF recall_LR fpr_RF fpr_LR',numbers))
df=pd.DataFrame(vals,columns=['table','row','field','printed','recomputed','match'])
df.to_csv(d/'table_cells.csv',index=False)
print(df.groupby('table').agg(rows=('row','max'),cells=('match','size'),passed=('match','sum')))
print(df[~df.match].to_string(index=False))
assert df.match.all()
train=pd.read_csv(r/'training_bootstrap.csv')
u=train.pivot(index='iteration',columns='model',values='tp')
dif=u.RF-u.LR
rf=train[train.model=='RF']
assert [(dif>0).sum(),(dif==0).sum(),(dif<0).sum()]==[152,49,99]
assert np.allclose(np.quantile(dif,[.025,.5,.975],method='inverted_cdf'),[-4,1,5])
assert round(rf.oob_auc.mean(),3)==.780 and round(rf.oob_ap.mean(),3)==.598
assert nested[nested.family=='Selected'].model.value_counts().to_dict()=={'LR_C0.1':9,'RF_leaf3':5,'RF_leaf5':1}
assert np.allclose([nested.oof_cost_cutoff.min(),nested.oof_cost_cutoff.max()],[.09,.29])
print('Training resamples, nested selection counts and threshold limits passed.')
