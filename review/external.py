"""Replicate the review quota within each public cohort using its documented outcome."""
import re
import hashlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from capacity import ROOT, OUT, inputs, select, measures, ranked, scores_for
from validation import oof_scores, group_stats

DATA=ROOT/'public_data'


def japan():
    text=(DATA/'credit.lisp').read_text().lower().split('(def-rule',1)[0]
    text=re.sub(r';[^\n]*','',text)
    blocks={b.split()[0]:b for b in text.split('(def-pred ')[1:]}
    labels=blocks['credit_screening']
    yes={int(i) for i in re.findall(r'\(s(\d+)\)',labels.split(':pos')[1].split(':neg')[0])}
    no={int(i) for i in re.findall(r'\(s(\d+)\)',labels.split(':neg')[1])}
    ids=range(1,126)
    assert not (yes&no) and (yes|no)==set(ids)
    x=pd.DataFrame(index=ids)
    for field in ['deposit','monthly_payment','numb_of_months','numb_of_years_in_company','purchase_item']:
        values=re.findall(r'\(s(\d+)\s+([^\s()]+)\)',blocks[field])
        present={int(i) for i,v in values}
        assert len(present)==len(values)
        missing={15} if field=='numb_of_years_in_company' else set()
        assert set(ids)-present==missing
        series=pd.Series({int(i):v for i,v in values})
        x[field]=series if field=='purchase_item' else pd.to_numeric(series)
    jobless={int(i) for i in re.findall(r'\(s(\d+)\)',blocks['jobless'])}
    x['jobless']=[int(i in jobless) for i in ids]
    return x.reset_index(drop=True),np.array([int(i in no) for i in ids]),['purchase_item'],{}


def australia():
    frame=pd.read_csv(DATA/'australian.dat',sep=r'\s+',header=None)
    frame.columns=[f'A{i+1}' for i in range(15)]
    assert frame.shape==(690,15) and (frame.A15==0).sum()==383
    return frame.drop(columns='A15'),(frame.A15==0).to_numpy(int),[f'A{i}' for i in (1,4,5,6,8,9,11,12)],{}


def taiwan():
    df=pd.read_csv(DATA/'Taiwan.csv')
    y=df['default.payment.next.month'].to_numpy(int)
    assert df.shape==(30000,25) and df.ID.is_unique and int(y.sum())==6636
    groups={'sex':np.where(df.SEX.to_numpy()==1,'Recorded male','Recorded female'),
            'age':np.where(df.AGE.to_numpy()<30,'Age under 30','Age 30+')}
    assert set(df.SEX)=={1,2}
    x=df.drop(columns=['ID','SEX','MARRIAGE','AGE','default.payment.next.month'])
    return x,y,[c for c in x if c=='EDUCATION' or c.startswith('PAY_') and not c.startswith('PAY_AMT')],groups


def run():
    rows=[]; decisions=[]; paired=[]; groups=[]
    _,_,_,models,_,_=inputs()
    for dataset,loader in [('Australia',australia),('Japan',japan),('Taiwan',taiwan)]:
        x,y,cat,audit=loader()
        num=[c for c in x if c not in cat]
        prep=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),
                                ('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),
                                OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat)])
        ids=np.arange(len(y))
        tr,te=train_test_split(ids,stratify=y,test_size=.2,random_state=42)
        dev=oof_scores(x,y,tr,prep,models,5,42)
        test=scores_for(tr,te,x,y,prep,models)
        flags={}
        for m in models:
            flags[m],_=select(test[m],te,20)
            _,cut=select(dev[m],tr,20)
            for label,flag in [('Exact quota',flags[m]),('OOF cutoff',test[m]>=cut)]:
                rows.append(dict(dataset=dataset,n_total=len(y),n_test=len(te),events=int(y[te].sum()),
                                 model=m,policy=label,devcut=cut,**measures(y[te],flag)))
            for group_name,values in audit.items():
                groups.extend(group_stats(y[te],flags[m],values[te],te,m,dataset))
        assert flags['RF'].sum()==flags['LR'].sum()
        truth=y[te]; a=int(truth[flags['RF']&~flags['LR']].sum()); b=int(truth[flags['LR']&~flags['RF']].sum())
        rng=np.random.default_rng(6021)
        strata=[np.flatnonzero(truth==v) for v in [0,1]]
        delta=[]
        k=int(flags['RF'].sum())
        for _ in range(2000):
            ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in strata])
            n=[truth[ix[ranked(test[m][ix],te[ix])[:k]]].sum() for m in models]
            delta.append(n[0]-n[1])
        lo,hi=np.quantile(delta,[.025,.975],method='inverted_cdf')
        paired.append(dict(dataset=dataset,rf_only_bad=a,lr_only_bad=b,difference=a-b,ci_lo=int(lo),
                           ci_hi=int(hi),p=binomtest(a,a+b).pvalue if a+b else 1.))
        decisions.append(pd.DataFrame(dict(dataset=dataset,source_row=te,positive=truth,RF=test['RF'],
                                           LR=test['LR'],RF_queue=flags['RF'],LR_queue=flags['LR'])))
        print(dataset,'finished',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'external_metrics.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'external_paired.csv',index=False)
    pd.DataFrame(groups).to_csv(OUT/'taiwan_groups.csv',index=False)
    pd.concat(decisions).to_csv(OUT/'external_queues.csv',index=False)
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in DATA.iterdir() if f.is_file()}
    print(hashes)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()

