"""Export the exact partition recipes. Recompute nested selection from independently fitted models."""
from pathlib import Path
import sys, json, csv
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.base import clone
from threadpoolctl import threadpool_limits
from scipy.optimize import root
from scipy.special import expit, logit
from scipy.interpolate import interp1d
from scipy.optimize import isotonic_regression
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(ROOT/'review'))
from capacity import inputs
from external import australia,japan,taiwan
dest=out/'folds'
diag=out/'diagnostics'
dest.mkdir(exist_ok=True);diag.mkdir(exist_ok=True)
r=out/'results'
x,y,prep,models,tr,te=inputs()
np.testing.assert_array_equal(pd.read_csv(r/'test_scores.csv').source_row,te)
np.testing.assert_array_equal(pd.read_csv(r/'oof_scores.csv').source_row,tr)
(diag/'model_parameters.json').write_text(json.dumps({name:v.get_params() for name,v in models.items()},indent=2,sort_keys=True)+'\n')

def splits(ids,target,n,seed):
    return [(ids[a],ids[b]) for a,b in StratifiedKFold(n,shuffle=True,random_state=seed).split(ids,target[ids])]

def membership(ids,parts):
    z={int(i):j for j,(_,b) in enumerate(parts,1) for i in b}
    assert len(z)==len(ids)==sum(len(b) for _,b in parts)
    assert all(not set(a).intersection(b) for a,b in parts)
    return [z[i] for i in ids]

def export():
    ext=pd.read_csv(r/'external_queues.csv')
    rows=[]
    for label,loader in [('Germany',None),('Australia',australia),('Japan',japan),('Taiwan',taiwan)]:
        yy=y if loader is None else loader()[1]
        a,b=train_test_split(np.arange(len(yy)),test_size=.2,stratify=yy,random_state=42)
        if loader is None:
            assert np.array_equal(a,tr) and np.array_equal(b,te)
        else:
            extb=ext[ext.dataset==label]
            assert np.array_equal(b,extb.source_row) and np.array_equal(yy[b],extb.positive)
        folds=membership(a,splits(a,yy,5,42))
        if label=='Germany':
            assert np.array_equal(folds,pd.read_csv(r/'oof_scores.csv').fold)
        for part,ix,ff in [('development',a,folds),('test',b,[0]*len(b))]:
            rows.extend([label,i,part,j,yy[i],k] for j,(i,k) in enumerate(zip(ix,ff)))
        if label=='Japan':
            assert int(14 in a)==1
            xt=loader()[0].numb_of_years_in_company
            tmp=[dict(training='development',median=xt.iloc[a].median(),s15_role='train')]
            for j,(aa,bb) in enumerate(splits(a,yy,5,42),1):
                tmp.append(dict(training=f'OOF {j}',median=xt.iloc[aa].median(),
                                s15_role='train' if 14 in aa else 'validation'))
            pd.DataFrame(tmp).to_csv(diag/'japan_tenure.csv',index=False)
    pd.DataFrame(rows,columns=['dataset','source_row','partition','position','positive','oof_fold']).to_csv(dest/'splits.csv',index=False)
    original=pd.DataFrame({'source_row':tr,'leave_one_out':np.arange(len(tr))+1})
    for k in [5,10]:
        original['stratified'+str(k)]=membership(tr,splits(tr,y,k,42))
        original['kfold'+str(k)]=membership(tr,[(tr[a],tr[b]) for a,b in KFold(k,shuffle=True,random_state=42).split(tr)])
    original.to_csv(dest/'germany_original.csv',index=False)
    rows=[]
    for task,seeds in [('nested',[199,299,399]),('calibration',[42]),('target_encoding',[42])]:
        for rep,seed in enumerate(seeds,1):
            for j,(a,b) in enumerate(splits(tr,y,5,seed),1):
                inner=seed+j if task=='nested' else 169+j if task=='calibration' else 42
                f=membership(a,splits(a,y,3,inner))
                for ix,role,folds in [(a,'train',f),(b,'validation',[0]*len(b))]:
                    rows.extend([task,rep,seed,j,role,inner,i,pos,k] for pos,(i,k) in enumerate(zip(ix,folds)))
    pd.DataFrame(rows,columns=['task','repeat','outer_seed','outer_fold','outer_role','inner_seed','source_row','position','inner_fold']).to_csv(dest/'germany_inner_outer.csv',index=False)

def select_cutoff(yy,p):
    grid=np.linspace(.05,.95,181)
    pred=p[:,None]>=grid
    tp=pred.T@yy
    fp=pred.sum(axis=0)-tp
    fn=yy.sum()-tp
    f1=2*tp/(2*tp+fp+fn)
    return grid[np.lexsort((grid,abs(grid-.5),-f1,fp+5*fn))[0]]

def estimate(pipeline,train,test):
    return clone(pipeline).fit(x.iloc[train],y[train]).predict_proba(x.iloc[test])[:,1]

def check_nested():
    # Independent orchestration with the original input/feature definitions and estimator classes.
    inner_rows=[]; outer_rows=[]; calibration_rows=[]; dev_pred={}
    candidates={f'RF_leaf{k}':clone(models['RF']).set_params(min_samples_leaf=k) for k in (3,5)}
    candidates.update({'LR_C0.1':clone(models['LR']).set_params(C=.1),'LR_C1':models['LR']})
    summary=pd.read_csv(r/'nested_cv.csv').set_index(['repeat','fold','family'])
    cal=pd.read_csv(r/'calibration.csv').set_index(['model','method'])
    dev=pd.read_csv(r/'oof_scores.csv').set_index('source_row')
    for task,seed,rep in [('nested',199,1),('nested',299,2),('nested',399,3),('calibration',42,1)]:
        for j,(a,b) in enumerate(splits(tr,y,5,seed),1):
            inner=seed+j if task=='nested' else 169+j
            choices=candidates if task=='nested' else models
            ap={}; threshold={}
            for name,est in choices.items():
                pipe=make_pipeline(prep,est)
                p=np.full(len(y),np.nan)
                for u,v in splits(a,y,3,inner):
                    p[v]=estimate(pipe,u,v)
                assert np.isfinite(p[a]).all() and np.isnan(p[b]).all()
                if task=='calibration':
                    for method,values in calibrate(p[a],y[a],dev.loc[b,name].to_numpy()).items():
                        dev_pred.setdefault((name,method),np.full(len(y),np.nan))[b]=values
                    continue
                ap[name]=average_precision_score(y[a],p[a])
                threshold[name]=select_cutoff(y[a],p[a])
                inner_rows.append([rep,j,name,ap[name],threshold[name]])
            if task=='calibration': continue
            fitted={}
            for family in ('RF','LR','Selected'):
                name=max([n for n in ap if family=='Selected' or n.startswith(family)],key=ap.get)
                row=summary.loc[rep,j,family]
                assert row.model==name and abs(row.inner_ap-ap[name])<1e-10
                if name not in fitted: fitted[name]=estimate(make_pipeline(prep,choices[name]),a,b)
                pt=fitted[name]
                assert abs(row.outer_ap-average_precision_score(y[b],pt))<1e-10
                assert abs(row.oof_cost_cutoff-threshold[name])<1e-10
                order=sorted(range(len(b)),key=lambda i:(-pt[i],b[i]))
                selected=np.zeros(len(b),bool);selected[order[:32]]=True
                at_cut=pt>=threshold[name]
                for col,flag in [('cost',selected),('cutoff_cost',at_cut)]:
                    cost=(sum(y[b][~flag])*5+sum(1-y[b][flag]))/len(b)
                    assert abs(row[col]-cost)<1e-10
                assert row.tp==sum(y[b][selected])
                outer_rows.extend([rep,j,family,name,i,y[i],score,int(flag),int(t)] for i,score,flag,t in zip(b,pt,selected,at_cut))
    pd.DataFrame(inner_rows,columns=['repeat','fold','candidate','inner_ap','cutoff']).to_csv(diag/'nested_candidates.csv',index=False)
    pd.DataFrame(outer_rows,columns=['repeat','fold','family','selected_model','source_row','bad','score','selected_32','at_cutoff']).to_csv(diag/'nested_predictions.csv',index=False)
    cdf=pd.DataFrame({'source_row':tr,'bad':y[tr]})
    for pair,p in dev_pred.items():
        assert np.isfinite(p[tr]).all() and np.isnan(p[te]).all()
        assert np.isclose(select_cutoff(y[tr],p[tr]),cal.loc[pair,'threshold'])
        cdf['_'.join(pair)]=p[tr]
    cdf.to_csv(diag/'cross_calibration.csv',index=False)

def recalibrate(yy,v):
    X=np.column_stack([np.ones(len(v)),v])
    res=root(lambda b: X.T@(expit(X@b)-yy),[0.,1.])
    assert res.success
    return res.x

def calibrate(p,yy,t):
    # Refit the sigmoid by its score equations and isotonic means via SciPy PAVA.
    intercept,slope=recalibrate(yy,p)
    u,inverse,n=np.unique(p,return_inverse=True,return_counts=True)
    means=np.bincount(inverse,weights=yy)/n
    fitted=isotonic_regression(means,weights=n.astype(float)).x
    return {'Raw':t,'Platt':expit(intercept+slope*t),'Isotonic':np.interp(t,u,fitted)}

def check_calibration():
    dev=pd.read_csv(r/'oof_scores.csv')
    test=pd.read_csv(r/'test_scores.csv')
    cal=pd.read_csv(r/'calibration.csv').set_index(['model','method'])
    outp=test[['source_row','bad']].copy()
    for m in models:
        for method,v in calibrate(dev[m].values,y[tr],test[m].values).items():
            outp[m+'_'+method]=v
            row=cal.loc[m,method]
            ab=recalibrate(y[te],logit(np.clip(v,1e-6,1-1e-6)))
            np.testing.assert_allclose(ab,[row.intercept,row.slope],atol=1e-4,rtol=0)
            assert abs(np.mean((y[te]-v)**2)-row.brier)<1e-7
            for bins in [5,10,15]:
                groups=np.minimum(bins-1,(v*bins).astype(int))
                ece=np.abs(np.bincount(groups,weights=v-y[te])).sum()/len(v)
                assert abs(ece-row['ece'+str(bins)])<1e-7
            flags=v>=row.threshold
            assert flags.sum()==row.k and y[te][flags].sum()==row.tp
    outp.to_csv(diag/'calibrated_test_scores.csv',index=False)

with threadpool_limits(1):
    export()
    check_calibration()
    check_nested()
print('All fold identities, calibration estimates, cutoffs and 45 nested rows passed.')
