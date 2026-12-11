# visits on top of exp2's models, scored against every real contact
import sys; sys.path[:0]=['.cache','activity','.']
from exp2 import *; import evaluate as E, __main__; __main__.Split=Split
data,res,settled_=pickle.load(open('.cache/exp2.pkl','rb')); F.SETTLED.update(settled_); S=F.SPLIT['practice']
def prep(s,k):
    r=Recogniser(res[s][k]); return [r.judge({**row,'people':[dict(p) for p in row['people']]}) for row in F.settle_all(s)]
J={k:{s:prep(s,k) for s in S} for k in ('joint','split')}
def steady(rows,mk):
    st,c=mk(),Recogniser(None).contacts; out=[]
    for r in rows: out+=[c(d) for d in st({**r,'people':[dict(p) for p in r['people']]})]
    return out+[c(d) for d in st({'t':rows[-1]['t']+9,'film':rows[-1]['film'],'zones':rows[-1]['zones'],'people':[],'asked':{},'seen':{}})]
def visits(rows,pause=5,away=1.,short=1.5,rub=.5,rubs=1.,dwell=1.,ps=1.,arrive=1.5):
    Q={}; out=[]
    def end(i,q):
        v=q['v']; q['v']=None
        if v and v['n']>=dwell: out.append(('leave' if v['P']>=ps else 'leave things',v['last'],i))
    for r in rows:
        t=r['t']
        for i,q in Q.items():
            if q['v'] and t-q['seen']>=pause: end(i,q)
        for p in r['people']:
            if p['role']!='staff': continue
            i=p['id']; q=Q.setdefault(i,{'first':t,'seen':t,'v':None,'r':(-9,0),'rub':0}); dt=min(t-q['seen'],.3); q['seen']=t
            a=r['asked'].get((t,p['raw']))
            if a: q['r']=(t,a['rubbing'])
            d=p['doing']; q['rub']=q['rub']+dt if d=='N' and t-q['r'][0]<=1.3 and q['r'][1]>=rub else 0
            v=q['v']
            if d!='N':
                if not v: v=q['v']={'n':0,'P':0,'ps':None,'in':0,'last':t}
                v['last']=t; v['n']+=dt
                if d=='P':
                    if v['ps'] is None: v['ps']=t
                    v['P']+=dt
                if v['P']>=ps and not v['in']:
                    v['in']=1
                    if v['ps']-q['first']>=arrive: out.append(('arrive',v['ps'],i))
            elif v:
                far=p.get('hands') and all(max(x[:3])<-away for x,_ in p['hands'].values()); g=t-v['last']
                if g>=pause or g>=short and (q['rub']>=rubs or far): end(i,q)
    for i,q in Q.items(): end(i,q)
    return sorted(out,key=lambda e:e[1])
def score(s,rep,merge=False,tol=3,show=False):
    fr=F.settle_all(s); ids=collections.defaultdict(set)
    for r in fr:
        for n,sp in LABELS[s].items():
            for a,b,w,*wh in sp:
                if a<=r['film']<=b:
                    p=person_at(r,wh)
                    if p: ids[n].add(p['id'])
    vis=lambda t: any(a-.5<=t<=b+.5 and z for a,b,z in F.views(s))
    real=[c for c in changes(s) if vis(c[1]) or vis(c[2])]; m=lambda k:'leave' if merge and k=='leave things' else k
    reps=[(m(k),F.film_time(t,fr),i) for k,t,i in rep]; hit=set(); good=0; bad=[]; skip=0
    for k,t,i in reps:
        j=next((j for j,(n,a,b,w) in enumerate(real) if j not in hit and m(n)==k and a-tol<=t<=b+tol and i in ids[w]),None)
        if j is not None: hit.add(j); good+=1
        elif unsure(s,t): skip+=1
        else: bad.append((k,round(t,1)))
    if show: print(s,f'{len(hit)}/{len(real)}','missed',[(n,a,b) for j,(n,a,b,w) in enumerate(real) if j not in hit],'false',bad,'unsure',skip)
    return len(hit),len(real),good,len(bad),skip
def total(J,mk=Steady,show=False,merge=False,**k):
    return np.sum([score(s,visits(steady(J[s],mk),**k),merge,show=show) for s in S],0)
def line(n,x): print(f'{n:44} found {x[0]}/{x[1]} {x[0]/x[1]:.0%}  right {x[2]}/{x[2]+x[3]} {x[2]/max(1,x[2]+x[3]):.0%} unsure {x[4]}  F1 {2*x[0]/(x[1]+x[2]+x[3]):.2f}',flush=True)
def seconds(J,mk=Steady):
    C=collections.Counter()
    for s in S:
        for r in steady(J[s],mk):
            for sp in LABELS[s].values():
                for a,b,w,*wh in sp:
                    if a<=r['film']<=b:
                        p=person_at(r,wh)
                        if p: C[w if w in 'PS' else 'N',p['doing']]+=1
    n=sum(C.values()); return f"second by second: touching or not {sum(v for (a,b),v in C.items() if (a=='N')==(b=='N'))/n:.0%}, exact {sum(v for (a,b),v in C.items() if a==b)/n:.0%}"
if __name__=='__main__':
    for k in J:
        print(k,seconds(J[k])); line(k,total(J[k])); line(k+', 4 and 5 as one',total(J[k],merge=True))
        for pa in (3,8): line(f'{k} pause {pa}',total(J[k],pause=pa))
        line(k+' no rub',total(J[k],rub=9))
        for mk,n in ((lambda:Steady(kind=60),'kind 60'),(lambda:Steady(span=.5),'span .5'),(lambda:Steady(lag=2.5),'lag 2.5')): line(k+' '+n,total(J[k],mk))
    total(J['split'],show=True)
