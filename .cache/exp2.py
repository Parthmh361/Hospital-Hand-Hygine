# retrain with the complete labels, close-ups cut consistently; compare mixes second by second and as whole activities
import sys,warnings,pickle,collections,os; warnings.filterwarnings('ignore'); sys.path[:0]=['activity','.']
import numpy as np, scenes_film as F, train as T; from labels import LABELS,person_at,changes,unsure
from recognise import *; from sklearn.linear_model import LogisticRegression
CUT={'012':[(42.4,45.6)],'022':[(14.3,24.6)],'034':[(9.7,17.4),(28.0,34.2)]}
_v=F.views
F.views=lambda s:[(a,b,[] if any(abs(a-x)<.2 and abs(b-y)<.2 for x,y in CUT.get(s,[])) else z) for a,b,z in _v(s)]
def labelled(s):
    out=[]
    for r in F.settle_all(s):
        for spans in LABELS[s].values():
            for a,b,w,*wh in spans:
                if a<=r['film']<=b:
                    p=person_at(r,wh)
                    if p: out.append((r,p,w if w in 'PS' else 'N'))
    return out
T.labelled=labelled
def fit_split(ev,scenes):
    x,y,w=T.gather(ev,scenes,lambda e:[e['x']])
    a=LogisticRegression(C=.3,max_iter=3000,class_weight='balanced').fit(x[:,TI],y<2,sample_weight=w)
    k=y<2; b=LogisticRegression(C=.3,max_iter=3000,class_weight='balanced').fit(x[k][:,KI],y[k]==0,sample_weight=w[k])
    return Split(a,b)
TI,KI=[0,2,4],[1,3,5]
class Split:
    def __init__(s,a,b): s.a,s.b=a,b
    def predict_proba(s,x):
        t=s.a.predict_proba(x[:,TI])[:,1]; k=s.b.predict_proba(x[:,KI])[:,1]; return np.stack([t*k,t*(1-k),1-t],1)
if __name__=='__main__':
    S=F.SPLIT['practice']; data={s:T.examples(s) for s in S}
    print({s:[sum(e['label']==i for e in d) for i in range(3)] for s,d in data.items()},flush=True)
    evs={}; res={}
    for s in S:
        rest=[q for q in S if q!=s]
        # evidence about the other scenes, from models that saw neither it nor s
        ev={}
        for q in rest:
            r2=[z for z in rest if z!=q]; part=Touch(T.fit_hands(data,r2),T.fit_looks(data,r2),None)
            ev[q]=[{'x':x,'label':e['label']} for x,e in zip(part.evidence([(e['hands'],e['seen'],e['asked']) for e in data[q]]),data[q])]
        h,l=T.fit_hands(data,rest),T.fit_looks(data,rest)
        res[s]={'joint':Touch(h,l,T.fit_mix(None,rest,ev)),'split':Touch(h,l,fit_split(ev,rest))}; print(s,end=' ',flush=True)
    pickle.dump((data,res,dict(F.SETTLED)),open('.cache/exp2.pkl','wb'))
    y=[e['label'] for s in S for e in data[s]]
    for k in ('joint','split'): T.report(k,y,np.concatenate([res[s][k]([(e['hands'],e['seen'],e['asked']) for e in data[s]]) for s in S]))
