from engine import *
c=float(Path('real/choice.txt').read_text())
T,Y,mu=data('test')
out=[]
for cap in [.10,.05,.2]:
 dc,dv=(mu[1]-mu[0]).T
 pp=list(paths(dv,int(len(T)*cap),[dc,dv]))
 for ab in [(.85,.85),(.8,.9),(.7,.95)]:
  r=study(T,Y,mu,cap=cap,tunes=(c,),ab=ab,abl=(cap==.1 and ab[0]==.85),pp=pp)
  print(cap,ab,r.groupby('method').agg({'C':'median','V':'median','decision':'sum'}),flush=True)
  out.append(r)
pd.concat(out,ignore_index=True).to_csv('real/primary.csv',index=False)
