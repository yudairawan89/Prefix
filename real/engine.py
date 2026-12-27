import numpy as np,pandas as pd,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bounds import bounds,weights,fractions,classify
from direct import direct
def data(part):
 a=np.load(part+'.npy',mmap_mode='r')
 prefix='real/val' if part=='val' else ''
 mu=np.stack([np.stack([np.load(f'{prefix}m{t}_{j}.npy') for j in (13,14)],axis=1) for t in [0,1]])
 return a[:,12].astype(int),a[:,13:15].astype(int),mu
def paths(dv,k,ranking):
 mask=np.zeros(len(dv),bool);mask[np.argsort(-dv,kind='stable')[:k]]=True
 outside,inside=np.flatnonzero(~mask),np.flatnonzero(mask)
 for weight in weights:
  score=ranking[0]+weight*ranking[1]
  yield (outside[np.argsort(-score[outside],kind='stable')[:int(.4*k)]],inside[np.argsort(score[inside],kind='stable')[:int(.4*k)]])
def study(T,Y,mu,p=.85,cap=.10,ranking=None,tunes=(.5,),ab=None,abl=False,pp=None):
 n=len(T);k=int(n*cap);g=(fractions*k).astype(int)
 if ab is None:ab=p,p
 prob=np.array([1-p,p]);low=np.array([1-ab[1],ab[0]]);high=np.array([1-ab[0],ab[1]])
 B=1/low.min();ell=np.log(120/.05)
 dc,dv=(mu[1]-mu[0]).T
 if ranking is None:ranking=dc,dv
 if pp is None:pp=list(paths(dv,k,ranking))
 def count(ix):
  v=Y[ix];w=np.column_stack((v,v[:,1]-v[:,0]))
  return np.stack((T[ix,None]*w,(1-T[ix,None])*w),1).cumsum(0)[g-1]
 cnt=np.stack([np.concatenate([count(e),count(d)],1) for e,d in pp])[None,...]
 bases={'Event':bounds(cnt,g,n,ab),'Grid':direct(cnt,g,n,ab)}
 rows=[]
 def record(i,j,name,L,U):
  assert np.isfinite(L).all() and (U>=L).all()
  rows.append([cap,ab[0],ab[1],weights[i],fractions[j],g[j],name,*L,*U,int(classify(L,U))])
 for name,(l,u) in bases.items():
  for i in range(5):
   for j in range(6):record(i,j,name,l[0,i,j],u[0,i,j])
 for i,(e,d) in enumerate(pp):
  ix=np.r_[e,d];di=np.repeat([1,-1],len(e))[:,None]
  t=T[ix]; y=Y[ix]; pred=mu[:,ix];fitted=pred[t,np.arange(len(t))]
  v=(pred*(1-pred)/prob[:,None,None]).sum(0)
  for centered in ([True,False] if abl else [True]):
   drift=di*(pred[1]-pred[0]) if centered else np.zeros_like(v)
   residual=di*(2*t[:,None]-1)*(y-(fitted if centered else 0))
   positive=residual/np.where(residual>=0,high[t,None],low[t,None])
   negative=-residual/np.where(residual<=0,high[t,None],low[t,None])
   var=v if centered else (pred/prob[:,None,None]).sum(0)
   for j,m in enumerate(g):
    ids=np.r_[0:m,len(e):len(e)+m];offset=drift[ids].sum(0);V=var[ids].sum(0)
    bas=[positive[ids],negative[ids]]
    def limits(stake,debit):
     out=[]
     for side,z in zip([1,-1],bas):
      bound=side*offset+(np.log1p(stake*z).sum(0)-debit)/stake
      out.append(side*np.maximum(-2*m,bound-1e-7)*1e5/n)
     return out
    for c in tunes:
     stake=np.minimum(.95/B,1/(np.sqrt(V/(2*ell))+c*B))
     L,U=limits(stake,ell)
     record(i,j,('Residual' if centered else 'Raw')+str(c),L,U)
    if centered and abl:
     grid=[limits(.95/B*2**(-a),ell+np.log(12)) for a in range(12)]
     record(i,j,'ResidualGrid',np.max([q[0] for q in grid],axis=0),np.min([q[1] for q in grid],axis=0))
 r=pd.DataFrame(rows,columns='cap pmin pmax weight fraction pairs method LC LV UC UV decision'.split())
 r['C']=r.UC-r.LC;r['V']=r.UV-r.LV
 return r
if __name__=='__main__':
 tr=study(*data('val'),tunes=(.25,.5,.75,1.),abl=True)
 tr.to_csv('real/validation.csv',index=False)
 med=tr.groupby('method')[['C','V']].median()
 loss=(med/med.loc['Grid']).mean(axis=1)
 print(med.assign(score=loss))
 choice=loss[[f'Residual{x}' for x in [.25,.5,.75,1.]]].idxmin()
 Path('real/choice.txt').write_text(choice.replace('Residual',''))
