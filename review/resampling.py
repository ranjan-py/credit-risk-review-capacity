"""Independent fold-level replication of the eight archived class-resampling comparisons.

Implements the sampling rules locally, using the original preprocessing and logistic
model. Compares every fold against the saved original imbalanced-learn experiment.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from capacity import ROOT, OUT, SEED, inputs, select, measures

METHODS = ('RandomOver','RandomUnder','SMOTE','ADASYN','Tomek','SMOTEENN','SMOTETomek','SMOTENC')

def nearest(base, query, count):
    return NearestNeighbors(n_neighbors=count+1).fit(base).kneighbors(query, return_distance=False)[:,1:]

def interpolate(matrix, label, name, group_widths):
    rng = np.random.RandomState(SEED)
    positive = matrix[label==1]
    n = int((label==0).sum() - len(positive))
    if name == 'ADASYN':
        mixed = nearest(matrix,positive,5)
        density = (label[mixed]==0).mean(axis=1)
        amounts = np.rint(n*density/density.sum()).astype(int)
        rows = np.repeat(np.arange(len(positive)),amounts)
        columns = rng.choice(5,size=len(rows))
        steps = rng.uniform(size=(len(rows),1))
        neighborhood = nearest(positive,positive,5)
    else:
        # At the original mixed-type SMOTENC distance each categorical mismatch
        # contributes one squared median within-class continuous standard deviation.
        distances = positive
        numeric_count = matrix.shape[1]-sum(group_widths)
        if name == 'SMOTENC':
            distances = positive.copy()
            distances[:,numeric_count:] *= np.median(positive[:,:numeric_count].std(axis=0))/np.sqrt(2)
            distances = csr_matrix(distances)
        neighborhood = nearest(distances,distances,5)
        pairs = rng.randint(0,neighborhood.size,size=n)
        rows, columns = np.divmod(pairs,5)
        steps = rng.uniform(size=(n,1))
    result = positive[rows] + steps*(positive[neighborhood[rows,columns]]-positive[rows])
    if name == 'SMOTENC':
        tie_rng = np.random.RandomState(SEED)
        votes = positive[neighborhood[rows]].sum(axis=1)
        start = numeric_count
        for width in group_widths:
            counts = votes[:, start:start+width]
            ties = tie_rng.permutation(np.argwhere(np.isclose(counts,counts.max(axis=1,keepdims=True))))
            _, first = np.unique(ties[:,0],return_index=True)
            result[:,start:start+width] = 0
            result[ties[first,0],start+ties[first,1]] = 1
            start += width
    return np.vstack((matrix,result)), np.r_[label,np.ones(len(result),dtype=int)]

def sample(matrix, label, name, widths):
    rng = np.random.RandomState(SEED)
    pos, neg = np.flatnonzero(label), np.flatnonzero(label==0)
    if name == 'RandomOver':
        ids = np.r_[np.arange(len(label)),rng.choice(pos,len(neg)-len(pos),replace=True)]
        return matrix[ids],label[ids]
    if name == 'RandomUnder':
        ids = np.r_[rng.choice(neg,len(pos),replace=False),pos]
        return matrix[ids],label[ids]
    if name != 'Tomek':
        matrix,label = interpolate(matrix,label,name,widths)
    if name in ('Tomek','SMOTETomek'):
        other = nearest(matrix,matrix,1)[:,0]
        mutual = (other[other]==np.arange(len(label))) & (label[other]!=label)
        remove = mutual & ((label==0) if name=='Tomek' else True)
        return matrix[~remove],label[~remove]
    if name == 'SMOTEENN':
        neighbors = nearest(matrix,matrix,3)
        keep = (label[neighbors]==label[:,None]).all(axis=1)
        ids = np.r_[np.flatnonzero(keep & (label==0)),np.flatnonzero(keep & (label==1))]
        return matrix[ids],label[ids]
    return matrix,label

def main():
    x,y,prep,models,train,_ = inputs()
    cv = StratifiedKFold(5,shuffle=True,random_state=SEED)
    rows = []
    dev_scores = {m: np.full(len(train),np.nan) for m in METHODS}
    for fold,(a,b) in enumerate(cv.split(x.iloc[train],y[train]),1):
        fit = clone(prep).fit(x.iloc[train[a]])
        matrix = fit.transform(x.iloc[train[a]])
        valid = fit.transform(x.iloc[train[b]])
        encoder = fit.named_transformers_['cat'].steps[-1][1]
        widths = [len(c) for c in encoder.categories_]
        for name in METHODS:
            sampled, labels = sample(matrix,y[train[a]],name,widths)
            model = clone(models['LR']).fit(sampled,labels)
            p = model.predict_proba(valid)[:,1]
            dev_scores[name][b] = p
            rows.append(dict(name=name,fold=fold,n_fit=len(labels),average_precision=average_precision_score(y[train[b]],p),
                             roc_auc=roc_auc_score(y[train[b]],p),**measures(y[train[b]],p>=.5)))
    OUT.mkdir(exist_ok=True)
    archive = pd.read_csv(ROOT/'original/results/candidate_folds.csv')
    rows = pd.DataFrame(rows).merge(archive[['name','fold','average_precision','roc_auc']],
                                 on=['name','fold'],suffixes=('','_archived'),validate='one_to_one')
    rows.to_csv(OUT/'resampling_folds.csv',index=False)
    comparison = []
    for name,p in dev_scores.items():
        selected,_ = select(p,train,20)
        fr = rows[rows.name==name]
        comparison.append(dict(name=name,mean_ap=fr.average_precision.mean(),mean_archived_ap=fr.average_precision_archived.mean(),
                  max_fold_abs_ap=float(abs(fr.average_precision-fr.average_precision_archived).max()),
                  max_fold_abs_auc=float(abs(fr.roc_auc-fr.roc_auc_archived).max()),**measures(y[train],selected)))
    pd.DataFrame(comparison).to_csv(OUT/'resampling_summary.csv',index=False)
    print(pd.DataFrame(comparison)[['name','mean_ap','max_fold_abs_ap','max_fold_abs_auc','tp']].to_string(index=False))
if __name__ == '__main__':
    with threadpool_limits(1):
        main()
