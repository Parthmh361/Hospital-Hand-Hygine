from exp3 import *; import json
V=F.SPLIT['validation']; ev={}
for q in S:
    r2=[z for z in S if z!=q]; part=Touch(T.fit_hands(data,r2),T.fit_looks(data,r2),None)
    ev[q]=[{'x':x,'label':e['label']} for x,e in zip(part.evidence([(e['hands'],e['seen'],e['asked']) for e in data[q]]),data[q])]
touch=Touch(T.fit_hands(data,S),T.fit_looks(data,S),T.fit_mix(None,S,ev)); pickle.dump(touch,open('.cache/round2_touch.pkl','wb'))
caps=json.load(open('activity/captions.json')); KIND={1:'arrive',2:'arrive',3:'leave',4:'leave',5:'leave things'}
tot=[];tm=[];mk=mh=mm=0
for s in V:
    r=Recogniser(touch); rows=steady([r.judge({**x,'people':[dict(p) for p in x['people']]}) for x in F.settle_all(s)],Steady); rep=visits(rows)
    tot.append(score(s,rep,show=True)); tm.append(score(s,rep,True)); fr=F.settle_all(s); film=[(k,F.film_time(t,fr)) for k,t,i in rep]; print('   reports',[(k,round(t,1)) for k,t in film])
    for m,a,*_ in caps[s]['labels']:
        ok=any(k==KIND[m] and a-12<=t<=a+2 for k,t in film); ok2=any((k!='arrive')==(m>2) and a-12<=t<=a+2 for k,t in film); mk+=1; mh+=ok; mm+=ok2; print('   marked M',m,'at',a,'found' if ok else 'found as the other kind of leaving' if ok2 else 'missed')
x=np.sum(tot,0); line('VALIDATION ROUND 2',x); line('  4 and 5 as one',np.sum(tm,0))
print('margins: found',E.margin(x[0],x[1]),'right',E.margin(x[2],x[2]+x[3])); print(f'auditors\' marks found {mh}/{mk} {E.margin(mh,mk)}, leaving kinds as one {mm}/{mk}')
