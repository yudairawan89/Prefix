from bounds import *
import pandas as pd
import sys
stem=sys.argv[1] if len(sys.argv)>1 else 'm'
x=np.load('test.npy',mmap_mode='r');n=len(x);h=100000/n
pr=np.stack([np.stack([np.load(f'{stem}{t}_{y}.npy') for y in (13,14)],1) for t in (0,1)])
dc,dv=(pr[1]-pr[0]).T
r=np.random.default_rng(20261230)
rank=[];out=[];sens=[];ctr=[]
def counts(idx):
 a=x[idx,12:15].astype(int);t=a[:,:1];cw=a[:,1:];a=np.column_stack([cw,cw[:,1]-cw[:,0]])
 return np.cumsum(np.stack([a*t,a*(1-t)],axis=1),axis=0)[g-1]
def describe(idx):
 t=x[idx,12].astype(int);ip=(t/.85-(1-t)/.15)[:,None];obs=x[idx,13:15]
 aip=pr[1,idx]-pr[0,idx]+ip*(obs-pr[t,idx])
 return np.cumsum(np.column_stack([t,ip*obs,aip]),axis=0)[g-1]
for cap in [.1,.05,.2]:
 k=int(n*cap);g=(fractions*k).astype(int)
 paths=list(orders(dc,dv,k));cnt=[];records=[]
 for w,(E,D) in zip(weights,paths):
  assert len(E)==len(D)==g[-1] and not np.intersect1d(E,D).size
  ce,cd=counts(E),counts(D);cnt.append(np.concatenate([ce,cd],axis=1))
  e,d=describe(E),describe(D)
  for j,m in enumerate(g):
   records.append([cap,w,fractions[j],m,e[j,0],d[j,0],*ce[j].ravel(),*cd[j].ravel(),*((e[j,1:]-d[j,1:])*h)])
 cnt=np.array(cnt)[None,...]
 if cap==.1:np.save('primary_counts.npy',cnt)
 box=kl_bounds(cnt,g)
 for method,ab,ident,prefix,J in [('joint',(.85,.85),True,True,360),('narrow',(.8,.9),True,True,360),('wide',(.7,.95),True,True,360),('identity',(.85,.85),True,False,360),('prefix',(.85,.85),False,True,360),('raw',(.85,.85),False,False,360),('separate',(.85,.85),True,False,12),('two',(.85,.85),True,True,240)]:
  b=box if J==360 else kl_bounds(cnt,g,J)
  if J==240:b[0][...,2]=0;b[1][...,2]=g[None,None,:,None]
  lo,hi=[v*h for v in region(b,g,ab,ident,prefix)]
  for delta in [2,5,10]:
   for eps in [0,25,50]:
    cl=classify(lo,hi,delta,eps)
    sens.append([cap,method,delta,eps,*[(cl==i).sum() for i in [-1,0,1]],endpt(cl>=0,g/k)[0],endpt(cl>0,g/k)[0],*np.median(hi-lo,(0,1,2))])
  if method=='joint':
   for line,L,U in zip(records,lo.reshape(-1,2),hi.reshape(-1,2)):out.append(line+[*L,*U])
 if cap!=.1:continue
 mask=np.zeros(n,bool);mask[np.argsort(-dv,kind='stable')[:k]]=True
 outsiders=np.flatnonzero(~mask);inside=np.flatnonzero(mask)
 def record(tag,E,D,num=0):
  a,b=describe(E),describe(D)
  for j,m in enumerate(g):
   overlap=np.isin(E[:m],paths[0][0][:m]).mean() if tag!='random' else np.nan
   rank.append([tag,num,fractions[j],m,*((a[j,1:]-b[j,1:])*h),overlap])
 for w,(E,D) in zip(weights,paths):record(str(w),E,D)
 record('response',*next(orders(pr[1,:,0],dv,k,[0.])))
 for rep in range(100):
  E=r.choice(outsiders,size=g[-1],replace=False);D=r.choice(inside,size=g[-1],replace=False)
  record('random',E,D,rep)
pd.DataFrame(rank,columns='rule rep fraction m IP_C IP_V AIP_C AIP_V overlap'.split()).to_csv('rank.csv',index=False)
df=pd.DataFrame(out,columns='cap w f m Et Dt E1C E1V E1W E0C E0V E0W D1C D1V D1W D0C D0V D0W IP_C IP_V AIP_C AIP_V LC LV UC UV'.split());df.to_csv('benchmark.csv',index=False)
ss=pd.DataFrame(sens,columns='cap method delta eps excluded unresolved supported L U Cwidth Vwidth'.split());ss.to_csv('sensitivity.csv',index=False)
print(df.iloc[:30][['w','m','E0C','D0C','IP_C','IP_V','AIP_C','AIP_V','LC','LV','UC','UV']].round(2).to_string(index=False));print(ss.query('delta==5 and eps==50').round(3))
