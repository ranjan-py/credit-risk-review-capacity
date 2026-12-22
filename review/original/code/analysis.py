"""Credit risk case study. Run from the directory containing data/.
All learned operations are fitted within the training fold; final test set remains held out.
"""
from pathlib import Path
import json, hashlib, time, warnings
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder
from sklearn.pipeline import Pipeline as SKPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_classif, SelectFromModel
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, LeaveOneOut, cross_val_predict
from sklearn.metrics import (roc_auc_score,average_precision_score,accuracy_score,precision_score,recall_score,f1_score,balanced_accuracy_score,brier_score_loss,confusion_matrix,roc_curve,precision_recall_curve)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE, SMOTENC, ADASYN
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from imblearn.combine import SMOTEENN, SMOTETomek
from scipy.stats import norm, binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
threadpool_limits(1)
warnings.filterwarnings('ignore',category=FutureWarning)
SEED=42
ROOT=Path(__file__).resolve().parent.parent
D=ROOT/'data'; R=ROOT/'results'; F=ROOT/'figures'
R.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
raw=pd.read_csv(D/'SouthGermanCredit.asc',sep=r'\s+')
# Source code table and R reader agree that 0=bad, 1=good; reverse for positive-class default.
y=(1-raw.kredit).astype(int).to_numpy()
assert raw.shape==(1000,21) and y.sum()==300
X=raw.drop(columns=['kredit','famges','gastarb','alter']).copy()
X['log_amount']=np.log1p(X.hoehe)
X['log_duration']=np.log1p(X.laufzeit)
X['adverse_history']=(X.moral.isin([0,1])).astype(float)
X['short_employment']=(X.beszeit<=2).astype(float)
X['high_installment']=(X.rate==1).astype(float)
X['burden_employment']=X.high_installment*X.short_employment
X['burden_duration']=X.high_installment*X.log_duration
num=['hoehe','laufzeit','log_amount','log_duration','adverse_history','short_employment','high_installment','burden_employment','burden_duration']
cat=[c for c in X if c not in num]
for c in cat:X[c]=X[c].astype(str)
tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=SEED,stratify=y)
Xt=X.iloc[tr].reset_index(drop=True); yt=y[tr]; Xtest=X.iloc[te].reset_index(drop=True); ytest=y[te]
pd.DataFrame({'row_id':range(1000),'split':np.where(np.isin(np.arange(1000),tr),'development','test'),'default':y}).to_csv(R/'split_manifest.csv',index=False)
audit={'raw_shape':list(raw.shape),'missing':raw.isna().sum().to_dict(),'duplicates':int(raw.duplicated().sum()),'target_counts_original':raw.kredit.value_counts().to_dict(),'default_prevalence':float(y.mean()),'train_n':len(tr),'test_n':len(te),'train_defaults':int(yt.sum()),'test_defaults':int(ytest.sum()),'features':list(X),'num':num,'cat':cat,'sha256':hashlib.sha256((D/'SouthGermanCredit.asc').read_bytes()).hexdigest()}
(R/'audit.json').write_text(json.dumps(audit,indent=2))
raw.describe().to_csv(R/'descriptives.csv')

def make(model='LR',sampling='None',selection='All',encoding='onehot',imputation='median'):
    imp={'median':SimpleImputer(strategy='median'),'mean':SimpleImputer(strategy='mean'),'KNN':KNNImputer(n_neighbors=5),'Iterative':IterativeImputer(max_iter=10,random_state=SEED)}[imputation]
    nums=SKPipeline([('impute',imp),('scale',StandardScaler())])
    cats=SKPipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])
    if encoding=='target':
        cats=SKPipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',TargetEncoder(target_type='binary',smooth='auto',cv=3,shuffle=True,random_state=SEED))])
    prep=ColumnTransformer([('numeric',nums,num),('categorical',cats,cat)])
    samplers={'None':'passthrough','RandomOver':RandomOverSampler(random_state=SEED),'RandomUnder':RandomUnderSampler(random_state=SEED),'SMOTE':SMOTE(random_state=SEED),'ADASYN':ADASYN(random_state=SEED),'Tomek':TomekLinks(),'SMOTEENN':SMOTEENN(random_state=SEED),'SMOTETomek':SMOTETomek(random_state=SEED)}
    models={'LR':LogisticRegression(C=1,max_iter=2000,random_state=SEED),'WeightedLR':LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=SEED),'RF':RandomForestClassifier(n_estimators=250,min_samples_leaf=5,max_features='sqrt',random_state=SEED,n_jobs=1),'HGB':HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=7,l2_regularization=5,learning_rate=.05,random_state=SEED)}
    selectors={'All':'passthrough','MI':SelectKBest(lambda a,b:mutual_info_classif(a,b,random_state=SEED),k=20),'RFE':RFE(LogisticRegression(C=1,max_iter=2000),n_features_to_select=20,step=.2),'L1':SelectFromModel(LogisticRegression(C=.1,penalty='l1',solver='liblinear',max_iter=2000,random_state=SEED),threshold=1e-5)}
    if sampling=='SMOTENC':
        ordinal=SKPipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))])
        prep=ColumnTransformer([('numeric',nums,num),('categorical',ordinal,cat)])
        after=ColumnTransformer([('numeric','passthrough',list(range(len(num)))),('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),list(range(len(num),len(num)+len(cat))))])
        return Pipeline([('prep',prep),('sample',SMOTENC(categorical_features=list(range(len(num),len(num)+len(cat))),random_state=SEED)),('after',after),('select',selectors[selection]),('model',models[model])])
    return Pipeline([('prep',prep),('sample',samplers[sampling]),('select',selectors[selection]),('model',models[model])])

def metrics(y,p,t=.5):
    h=np.asarray(p)>=t; tn,fp,fn,tp=confusion_matrix(y,h,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,h),precision=precision_score(y,h,zero_division=0),recall=recall_score(y,h,zero_division=0),specificity=tn/(tn+fp),f1=f1_score(y,h,zero_division=0),balanced_accuracy=balanced_accuracy_score(y,h),roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),brier=brier_score_loss(y,p),cost=(5*fn+fp)/len(y),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
folds=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(Xt,yt))

def evaluate(name,config,foldset=folds,XX=Xt,yy=yt):
    oof=np.zeros(len(yy)); rr=[]
    for k,(a,b) in enumerate(foldset):
        m=make(**config); m.fit(XX.iloc[a],yy[a]); p=m.predict_proba(XX.iloc[b])[:,1];oof[b]=p
        rr.append(dict(name=name,fold=k+1,**metrics(yy[b],p)))
    return rr,oof

print('Starting model and resampling comparison',flush=True)
configs={'Logistic':{},'Weighted logistic':{'model':'WeightedLR'},'Random forest':{'model':'RF'},'Gradient boosting':{'model':'HGB'}}
for s in ['RandomOver','RandomUnder','SMOTE','ADASYN','Tomek','SMOTEENN','SMOTETomek','SMOTENC']:configs[s]={'sampling':s}
allrows=[]; probs={}
for name,cfg in configs.items():
    rr,oo=evaluate(name,cfg);allrows+=rr;probs[name]=oo
    print(name,round(np.mean([r['average_precision'] for r in rr]),4),flush=True)
cvdf=pd.DataFrame(allrows);cvdf.to_csv(R/'candidate_folds.csv',index=False)
summary=cvdf.groupby('name').agg({k:['mean','std'] for k in ['average_precision','roc_auc','precision','recall','f1','balanced_accuracy','cost','brier']})
summary.columns=['_'.join(c) for c in summary.columns]; summary=summary.sort_values('average_precision_mean',ascending=False);summary.to_csv(R/'candidate_summary.csv')
best=summary.index[0]; bestcfg=configs[best]; best_oof=probs[best]
print('Selected',best,flush=True)

# Preprocessing and selection sensitivities: all refitted inside each split.
sens=[]
for selection in ['All','MI','RFE','L1']:
    rr,_=evaluate(selection,{'selection':selection});sens+=rr
for encoding in ['target']:
    rr,_=evaluate('Target encoding',{'encoding':encoding});sens+=rr
pd.DataFrame(sens).to_csv(R/'feature_encoding_folds.csv',index=False)
basefit=make().fit(Xt,yt); names=basefit.named_steps['prep'].get_feature_names_out()
for selection in ['MI','RFE','L1']:
    fit=make(selection=selection).fit(Xt,yt);sel=fit.named_steps['select'];support=sel.get_support()
    pd.DataFrame({'feature':names,'selected':support}).to_csv(R/f'features_{selection}.csv',index=False)
coef=basefit.named_steps['model'].coef_[0]
pd.DataFrame({'feature':names,'coefficient':coef}).sort_values('coefficient',key=abs,ascending=False).to_csv(R/'coefficients.csv',index=False)

# No native missing cells: explicitly artificial, fixed MCAR sensitivity only.
masked=Xt.copy(); rng=np.random.default_rng(2026)
for c in ['hoehe','laufzeit']:
    ix=rng.choice(len(masked),size=80,replace=False); masked.loc[ix,c]=np.nan
# Recompute deterministic derivatives from masked raw fields so no hidden copies reveal masked values.
masked['log_amount']=np.log1p(masked.hoehe);masked['log_duration']=np.log1p(masked.laufzeit);masked['burden_duration']=masked.high_installment*masked.log_duration
imp_rows=[]
for method in ['median','mean','KNN','Iterative']:
    rr,_=evaluate(method,{'imputation':method},XX=masked);imp_rows+=rr
pd.DataFrame(imp_rows).to_csv(R/'imputation_stress_folds.csv',index=False)

# Validation scheme comparison at fixed baseline LR, no configuration selection here.
cvrows=[]; cvpool=[]
for label,splitter in [('KFold5',KFold(5,shuffle=True,random_state=SEED)),('KFold10',KFold(10,shuffle=True,random_state=SEED)),('Stratified5',StratifiedKFold(5,shuffle=True,random_state=SEED)),('Stratified10',StratifiedKFold(10,shuffle=True,random_state=SEED))]:
    rr,oo=evaluate(label,{},foldset=list(splitter.split(Xt,yt)));cvrows+=rr;cvpool.append({'strategy':label,**metrics(yt,oo)})
print('Full LOOCV on all 800 development loans',flush=True)
loo=np.zeros(len(yt));start=time.time()
for n,(a,b) in enumerate(LeaveOneOut().split(Xt)):
    mm=make().fit(Xt.iloc[a],yt[a]);loo[b]=mm.predict_proba(Xt.iloc[b])[:,1]
    if (n+1)%200==0:print('LOOCV',n+1,'seconds',round(time.time()-start,1),flush=True)
cvpool.append({'strategy':'LOOCV',**metrics(yt,loo)})
pd.DataFrame(cvrows).to_csv(R/'validation_folds.csv',index=False);pd.DataFrame(cvpool).to_csv(R/'validation_pooled.csv',index=False)

# Select threshold from development OOF costs only, then lock before touching test labels.
throws=[{'threshold':float(t),**metrics(yt,best_oof,t)} for t in np.linspace(.05,.95,181)]
tdf=pd.DataFrame(throws);tdf.to_csv(R/'threshold_development.csv',index=False)
# Min cost, then larger F1, then closest to 0.5 as deterministic tie-break.
tdf['distance']=(tdf.threshold-.5).abs();chosen=tdf.sort_values(['cost','f1','distance'],ascending=[True,False,True]).iloc[0];threshold=float(chosen.threshold)
champion=make(**bestcfg).fit(Xt,yt)
p=champion.predict_proba(Xtest)[:,1];q=basefit.predict_proba(Xtest)[:,1]
testresults=[{'model':best,'threshold':threshold,**metrics(ytest,p,threshold)},{'model':best+' at 0.5','threshold':.5,**metrics(ytest,p,.5)},{'model':'Logistic reference','threshold':.5,**metrics(ytest,q,.5)},{'model':'Always nondefault','threshold':.5,**metrics(ytest,np.repeat(yt.mean(),len(ytest)),.5)}]
pd.DataFrame(testresults).to_csv(R/'test_metrics.csv',index=False)
pd.DataFrame({'source_row':te,'default':ytest,'probability':p,'predicted':(p>=threshold).astype(int),'reference_prob':q}).to_csv(R/'test_predictions.csv',index=False)

# Training-set bootstrap with refitting and OOB validation, no test data involved.
print('Training bootstrap and OOB validation',flush=True)
rng=np.random.default_rng(300);boot=[];stability=[];probsum=np.zeros(800);counts=np.zeros(800)
for b in range(300):
    a=rng.integers(0,800,800);oob=np.setdiff1d(np.arange(800),np.unique(a));m=make(**bestcfg).fit(Xt.iloc[a],yt[a]);bp=m.predict_proba(Xt.iloc[oob])[:,1]
    boot.append({'iteration':b, 'oob_n':len(oob),**metrics(yt[oob],bp,threshold)})
    probsum[oob]+=bp;counts[oob]+=1
    stability.append(m.predict_proba(Xt.iloc[:40])[:,1])
    if (b+1)%100==0:print('Bootstrap',b+1,flush=True)
pd.DataFrame(boot).to_csv(R/'bootstrap_oob.csv',index=False)
pd.DataFrame({'source_row':tr,'default':yt,'oob_predictions':counts,'oob_probability':probsum/counts}).to_csv(R/'oob_predictions.csv',index=False)

# Fixed fitted model uncertainty on the 200 held-out cases: paired case bootstrap.
# BCa correction is calculated from the same bootstrap distribution and delete-one jackknife.
keys=['accuracy','precision','recall','specificity','f1','balanced_accuracy','roc_auc','average_precision','brier','cost']
point=metrics(ytest,p,threshold);rng=np.random.default_rng(900);B=5000
arr=[]
for b in range(B):
    ix=rng.integers(0,len(ytest),len(ytest));arr.append([metrics(ytest[ix],p[ix],threshold)[k] for k in keys])
arr=np.asarray(arr)
jack=np.array([[metrics(np.delete(ytest,j),np.delete(p,j),threshold)[k] for k in keys] for j in range(len(ytest))])
ci=[]
for j,k in enumerate(keys):
    vals=arr[:,j];theta=point[k];prop=(np.sum(vals<theta)+.5*np.sum(vals==theta))/B;z0=norm.ppf(np.clip(prop,1/(2*B),1-1/(2*B)))
    delta=jack[:,j].mean()-jack[:,j];denom=6*(np.sum(delta**2)**1.5);acc=float(np.sum(delta**3)/denom) if denom>0 else 0
    z=norm.ppf([.025,.975]);adj=norm.cdf(z0+(z0+z)/(1-acc*(z0+z)))
    low,hi=np.quantile(vals,[.025,.975]);bl,bh=np.quantile(vals,adj)
    ci.append({'metric':k,'estimate':theta,'percentile_low':low,'percentile_high':hi,'bca_low':bl,'bca_high':bh,'acceleration':acc,'bias_z0':z0})
pd.DataFrame(ci).to_csv(R/'test_bootstrap_ci.csv',index=False)

# Paired holdout comparison, sensitivity to business loss ratio and subgroup audit.
rng=np.random.default_rng(1100);diff=[]
for b in range(3000):
    ix=rng.integers(0,200,200);diff.append(average_precision_score(ytest[ix],p[ix])-average_precision_score(ytest[ix],q[ix]))
h=p>=threshold;ref=q>=.5;b01=int(np.sum((h==ytest)&(ref!=ytest)));b10=int(np.sum((h!=ytest)&(ref==ytest)))
comparisons={'ap_difference':float(average_precision_score(ytest,p)-average_precision_score(ytest,q)),'ap_diff_ci':np.quantile(diff,[.025,.975]).tolist(),'mcnemar_better':b01,'mcnemar_worse':b10,'mcnemar_exact_p':float(binomtest(min(b01,b10),b01+b10,.5).pvalue) if b01+b10 else 1.}
(R/'paired_comparison.json').write_text(json.dumps(comparisons,indent=2))
groups=[]
for label,mask in [('Age under 30',raw.iloc[te].alter.to_numpy()<30),('Age 30 or older',raw.iloc[te].alter.to_numpy()>=30),('Short employment',raw.iloc[te].beszeit.to_numpy()<=2),('Longer employment',raw.iloc[te].beszeit.to_numpy()>2)]:
    groups.append({'group':label,'n':int(mask.sum()),'defaults':int(ytest[mask].sum()),**metrics(ytest[mask],p[mask],threshold)})
pd.DataFrame(groups).to_csv(R/'subgroups.csv',index=False)
# Group empirical error rates by checking status for interpretable business findings.
err=[]
for s in sorted(raw.laufkont.unique()):
    mask=raw.iloc[te].laufkont.to_numpy()==s
    err.append({'status':int(s),'n':int(mask.sum()),'defaults':int(ytest[mask].sum()),**metrics(ytest[mask],p[mask],threshold)})
pd.DataFrame(err).to_csv(R/'status_errors.csv',index=False)
cs=[]
for ratio in [1,2,5,10]:
    opts=[]
    for t in np.linspace(.05,.95,181):
        met=metrics(yt,best_oof,t);opts.append((ratio*met['fn']+met['fp'],t))
    _,t=min(opts);met=metrics(ytest,p,t);cs.append({'fn_cost':ratio,'threshold_from_development':t,'test_cost_per_case':(ratio*met['fn']+met['fp'])/200,'fp':met['fp'],'fn':met['fn']})
pd.DataFrame(cs).to_csv(R/'cost_sensitivity.csv',index=False)

# Figures, sourced only from saved experiment outputs.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(10,3.7));
for pp,label in [(p,best),(q,'Logistic reference')]:
    fpr,tpr,_=roc_curve(ytest,pp);ax[0].plot(fpr,tpr,label=label)
    prec,rec,_=precision_recall_curve(ytest,pp);ax[1].plot(rec,prec,label=label)
ax[0].plot([0,1],[0,1],'--',color='gray');ax[0].set(xlabel='False positive rate',ylabel='Recall',title='Held-out ROC')
ax[1].axhline(.3,linestyle='--',color='gray');ax[1].set(xlabel='Recall',ylabel='Precision',title='Held-out precision and recall')
for a in ax:a.legend(fontsize=8)
fig.tight_layout();fig.savefig(F/'curves.png',dpi=180);plt.close(fig)
cm=confusion_matrix(ytest,h,labels=[0,1]);fig,ax=plt.subplots(figsize=(4.5,3.5));ax.imshow(cm,cmap='Blues');ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Nondefault','Default'],yticklabels=['Nondefault','Default'],xlabel='Predicted',ylabel='Observed',title=f'Locked threshold {threshold:.3f}')
for i in range(2):
    for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=16,color='white' if cm[i,j]>cm.max()/2 else 'black')
fig.tight_layout();fig.savefig(F/'confusion.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8.5,4));ss=summary.sort_values('average_precision_mean');ax.barh(ss.index,ss.average_precision_mean,xerr=ss.average_precision_std,color='#355b83');ax.set(xlabel='Mean average precision with fold SD',title='Development comparison using the same five folds');fig.tight_layout();fig.savefig(F/'comparison.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(9,3.5));bd=pd.DataFrame(boot);ax[0].hist(bd.roc_auc,bins=20,color='#355b83');ax[0].set(xlabel='OOB ROC AUC',ylabel='Iterations',title='Training bootstrap stability');ax[1].plot(tdf.threshold,tdf.cost,color='#355b83');ax[1].axvline(threshold,color='black',ls='--');ax[1].set(xlabel='Threshold',ylabel='Cost units per case',title='Development threshold selection');fig.tight_layout();fig.savefig(F/'stability.png',dpi=180);plt.close(fig)
meta={'best':best,'best_config':bestcfg,'threshold':threshold,'seed':SEED,'bootstrap_train_iterations':300,'bootstrap_test_iterations':B,'versions':{}}
import sklearn,imblearn,scipy
meta['versions']={'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'imbalanced-learn':imblearn.__version__}
(R/'metadata.json').write_text(json.dumps(meta,indent=2))
print(json.dumps({'metadata':meta,'test':testresults,'paired':comparisons},indent=2),flush=True)
