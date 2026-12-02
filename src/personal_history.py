"""Mood prediction from personal mood history (recent shares of each mood) vs the D2 baseline. Run: python src/personal_history.py"""
import sys; sys.path.insert(0,'src')
from lstm_baseline import *
r=load(); te=r.split.to_numpy()=='test'
tr=r[r.split!='test']
rates=(tr.groupby('id').MOOD.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=VALID,fill_value=0))
rates.columns=['rate_'+c for c in VALID]
r2=r.merge(rates,left_on='id',right_index=True,how='left')
# recent rate: share of each mood in that person's last 10 reports before this one
for c in VALID:
    r2['recent_'+c]=r2.groupby('id').MOOD.transform(lambda s:(s==c).astype(float).shift(1).rolling(10,min_periods=1).mean()).fillna(0)
def logit(cols):
    def design(df):
        o=pd.get_dummies(df[['slot','prev']].astype(str))
        for c in cols: o[c]=df[c].fillna(0)
        return o.astype(float)
    a=r2[r2.split!='test']; b=r2[r2.split=='test']
    Xa=design(a); Xb=design(b).reindex(columns=Xa.columns,fill_value=0)
    p=np.empty(len(r2),dtype=object); p[b.index]=LogisticRegression(max_iter=4000,class_weight='balanced').fit(Xa,a.MOOD).predict(Xb); return p
y=r2.MOOD.to_numpy()[te]; ids=r2.id.to_numpy()[te]
base=logit([])[te]
P={'+ person mood rates (train)':logit(['rate_'+c for c in VALID])[te],
   '+ last 10 reports':logit(['recent_'+c for c in VALID])[te],
   '+ last 10 reports + recovery x':logit(['recent_'+c for c in VALID]+['x'])[te]}
pr=rates.reindex(r2.id[te]).to_numpy(); P['person most common mood']=np.array(VALID)[pr.argmax(1)]
for k,p in P.items(): print(f'{k:34s} {balanced_accuracy_score(y,p):.3f}')
for k,v in bootstrap(y,P,base,ids).items(): print(f'{k:34s} vs logistic base {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]')
