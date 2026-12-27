# Exploratory follow-up for uncertain assignment. No modification to external evaluation.
from engine import *
T,Y,mu=data('test')
n=len(T);g=(fractions*(n//10)).astype(int)
dc,dv=(mu[1]-mu[0]).T
pp=list(paths(dv,n//10,[dc,dv]))
c=float(Path('real/choice.txt').read_text())
z=[]
for ab in [(.8,.9),(.7,.95)]:
 r=study(T,Y,mu,tunes=(c,),ab=ab,abl=True,pp=pp)
 print(ab,r.groupby('method')[['C','V']].median(),flush=True)
 z.append(r)
pd.concat(z,ignore_index=True).to_csv('real/envelope.csv',index=False)
