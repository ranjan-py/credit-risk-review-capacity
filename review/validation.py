"""Calibration, operating rules, subgroup diagnostics and nested validation in South German Credit."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder
from threadpoolctl import threadpool_limits
from capacity import ROOT, OUT, inputs, scores_for, select, measures, SEED


def oof_scores(x, y, ids, prep, models, nfolds, seed):
    scores = {name: np.empty(len(ids)) for name in models}
    cv = StratifiedKFold(nfolds, shuffle=True, random_state=seed)
    for a, b in cv.split(x.iloc[ids], y[ids]):
        predictions = scores_for(ids[a], ids[b], x, y, prep, models)
        for name, values in predictions.items():
            scores[name][b] = values
    return scores


def fitted_calibrators(train_score, target, evaluation):
    sigmoid = LogisticRegression(C=np.inf, max_iter=2000, tol=1e-10)
    sigmoid.fit(train_score[:, None], target)
    iso = IsotonicRegression(out_of_bounds='clip').fit(train_score, target)
    return {'Raw': evaluation, 'Platt': sigmoid.predict_proba(evaluation[:, None])[:, 1],
            'Isotonic': iso.predict(evaluation)}


def cost_threshold(y, score):
    options = []
    for cutoff in np.linspace(.05, .95, 181):
        flag = score >= cutoff
        tp = int(y[flag].sum())
        fn = int(y.sum()) - tp
        fp = int(flag.sum()) - tp
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        options.append((5 * fn + fp, -f1, abs(cutoff-.5), cutoff))
    return float(min(options)[-1])


def calibration_line(y, p):
    logits = logit(np.clip(p, 1e-6, 1 - 1e-6))
    design = np.column_stack([np.ones(len(y)), logits])
    def loss(beta):
        z = design @ beta
        return np.sum(np.logaddexp(0, z) - y*z), design.T @ (expit(z)-y)
    res = minimize(loss, [0., 1.], method='L-BFGS-B', jac=True)
    assert res.success
    return res.x


def bins(y, p, n):
    ix = np.minimum((p*n).astype(int), n-1)
    return [dict(bin=b, n=int(mask.sum()), mean_score=p[mask].mean(), observed=y[mask].mean())
            for b in range(n) if (mask := ix == b).any()]


def group_stats(y, flag, label, ids, model, dataset):
    rows = []
    for group in np.unique(label):
        mask = label == group
        sub_y, sub_f = y[mask], flag[mask]
        row = dict(dataset=dataset, group=group, model=model, n=int(mask.sum()),
                   positives=int(sub_y.sum()), flagged=int(sub_f.sum()), negatives=int((sub_y==0).sum()))
        for metric, n, k in [('recall', row['positives'], int(sub_y[sub_f].sum())),
                             ('fpr', row['negatives'], int((sub_y[sub_f]==0).sum())),
                             ('referral', row['n'], row['flagged'])]:
            row[metric] = k/n if n else np.nan
            interval = binomtest(k,n).proportion_ci(method='wilson') if n else (np.nan,np.nan)
            row[metric+'_lo'], row[metric+'_hi'] = interval
        rows.append(row)
    return rows


def benchmark():
    x,y,prep,models,tr,te=inputs()
    archive=pd.read_csv(ROOT/'original/results/test_predictions.csv')
    old=json.loads((ROOT/'original/results/metadata.json').read_text())
    forest=archive.probability.to_numpy()
    grid=pd.read_csv(ROOT/'original/results/threshold_development.csv')
    grid['distance']=(grid.threshold-.5).abs()
    t=grid.sort_values(['cost','f1','distance'],ascending=[True,False,True]).iloc[0].threshold
    assert np.isclose(t,old['threshold'])
    assert np.array_equal(forest >= old['threshold'], archive.predicted)
    dev=pd.read_csv(OUT/'oof_scores.csv')
    test=pd.read_csv(OUT/'test_scores.csv')
    assert np.array_equal(dev.source_row,tr) and np.array_equal(test.source_row,te)
    assert np.array_equal(test.RF.to_numpy()>=old['threshold'],archive.predicted)
    assert np.isclose(cost_threshold(y[tr],dev.RF.to_numpy()),old['threshold'])
    raw=pd.read_csv(ROOT/'original/data/SouthGermanCredit.asc',sep=r'\s+')
    groups=[np.where(raw.alter.to_numpy()[te]<30,'Age under 30','Age 30+'),
            np.where(raw.gastarb.to_numpy()[te]==1,'Foreign-worker code yes','Foreign-worker code no')]
    out_groups=[]
    for m in models:
        flags,_=select(test[m].to_numpy(),te,20)
        for group in groups:
            out_groups.extend(group_stats(y[te],flags,group,te,m,'Germany'))
    pd.DataFrame(out_groups).to_csv(OUT/'german_groups.csv',index=False)
    # Each outer calibrator sees OOF base scores from its own training subset only.
    methods=['Raw','Platt','Isotonic']
    cross={m:{c:np.empty(len(tr)) for c in methods} for m in models}
    outer=StratifiedKFold(5,shuffle=True,random_state=SEED)
    for f,(a,b) in enumerate(outer.split(x.iloc[tr],y[tr])):
        inner=oof_scores(x,y,tr[a],prep,models,3,170+f)
        for m in models:
            preds=fitted_calibrators(inner[m],y[tr[a]],dev[m].to_numpy()[b])
            for c,values in preds.items():
                cross[m][c][b]=values
    metrics=[]; bin_data=[]
    for m in models:
        final=fitted_calibrators(dev[m].to_numpy(),y[tr],test[m].to_numpy())
        for c,p in final.items():
            intercept,slope=calibration_line(y[te],p)
            t=cost_threshold(y[tr],cross[m][c])
            row=dict(model=m,method=c,brier=brier_score_loss(y[te],p),intercept=intercept,slope=slope,
                     threshold=t,**measures(y[te],p>=t))
            for count in (5,10,15):
                obs=bins(y[te],p,count)
                row[f'ece{count}']=sum(r['n']*abs(r['mean_score']-r['observed']) for r in obs)/len(te)
                bin_data.extend(dict(model=m,method=c,count=count,**r) for r in obs)
            # Monotone map; raw model score breaks isotonic ties, then immutable record ID.
            order=np.lexsort((te,-test[m].to_numpy(),-p))
            row['top40_tp']=int(y[te[order[:40]]].sum())
            metrics.append(row)
    pd.DataFrame(metrics).to_csv(OUT/'calibration.csv',index=False)
    pd.DataFrame(bin_data).to_csv(OUT/'reliability.csv',index=False)
    # Reconstruct the original target-encoding sensitivity on identical outer splits.
    cat_columns=prep.transformers[1][2]
    numeric=prep.transformers[0]
    cat=clone(prep.transformers[1][1])
    cat.steps[-1]=('encode',TargetEncoder(target_type='binary',smooth='auto',cv=3,shuffle=True,random_state=42))
    encoded=clone(prep).set_params(transformers=[numeric,('cat',cat,cat_columns)])
    reference=pd.read_csv(ROOT/'original/results/feature_encoding_folds.csv').query("name == 'Target encoding'")
    ap=[]
    for a,b in outer.split(x.iloc[tr],y[tr]):
        model=make_pipeline(clone(encoded),clone(models['LR'])).fit(x.iloc[tr[a]],y[tr[a]])
        ap.append(average_precision_score(y[tr[b]],model.predict_proba(x.iloc[tr[b]])[:,1]))
    err=float(np.max(np.abs(reference.average_precision.to_numpy()-ap)))
    assert err<1e-4
    (OUT/'method_checks.json').write_text(json.dumps(dict(threshold=float(old['threshold']),
        matched_decisions=len(te), target_encoder_folds=len(ap),max_abs_target_encoding_ap_difference=err),indent=2))


def nested():
    x,y,prep,models,tr,te=inputs()
    candidates={'RF_leaf3':clone(models['RF']).set_params(min_samples_leaf=3),
                'RF_leaf5':models['RF'],'LR_C0.1':clone(models['LR']).set_params(C=.1),'LR_C1':models['LR']}
    rows=[]
    for repeat,seed in enumerate([199,299,399],1):
        folds=StratifiedKFold(5,shuffle=True,random_state=seed)
        for fold,(a,b) in enumerate(folds.split(x.iloc[tr],y[tr]),1):
            train,valid=tr[a],tr[b]
            assert not set(train) & set(valid) and not set(te) & (set(train)|set(valid))
            oof=oof_scores(x,y,train,prep,candidates,3,seed+fold)
            ap={m:average_precision_score(y[train],p) for m,p in oof.items()}
            champions={family:max((m for m in candidates if m.startswith(family)),key=ap.get) for family in models}
            champions['Selected']=max(candidates,key=ap.get)
            predictions=scores_for(train,valid,x,y,prep,{m:candidates[m] for m in set(champions.values())})
            for family,m in champions.items():
                p=predictions[m]
                cutoff=cost_threshold(y[train],oof[m])
                flags,_=select(p,valid,20)
                rows.append(dict(repeat=repeat,fold=fold,family=family,model=m,n=len(valid),inner_ap=ap[m],
                                 outer_ap=average_precision_score(y[valid],p),oof_cost_cutoff=cutoff,
                                 cutoff_cost=measures(y[valid],p>=cutoff)['cost'],**measures(y[valid],flags)))
    pd.DataFrame(rows).to_csv(OUT/'nested_cv.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        benchmark()
        nested()

