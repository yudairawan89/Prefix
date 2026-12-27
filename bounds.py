"""Dimensions: batch, path, step, signed component (E1,E0,D1,D0), event (C,V,W)."""
import numpy as np
from scipy.special import kl_div
weights=[0,.02,.05,.10,.25]
fractions=np.array([.01,.025,.05,.1,.2,.4])
sign=np.array([1,-1,-1,1])
def kl_bounds(cnt,g,J=360):
 # Invert only for distinct (g,K) pairs.
 enc=cnt.astype(np.int64)*(int(max(g))+1)+np.array(g)[None,None,:,None,None]
 q,ix=np.unique(enc,return_inverse=True); k,n=divmod(q,int(max(g))+1);k=k.astype(float);n=n.astype(float)
 crit=np.log(2*J/.05)
 def side(lower):
  a=np.zeros_like(n) if lower else k.copy()
  b=k.copy() if lower else n.copy()
  for _ in range(57):
   mid=(a+b)*.5
   high=(kl_div(k,mid)+kl_div(n-k,n-mid)>crit)
   up=high if lower else ~high
   a=np.where(up,mid,a); b=np.where(up,b,mid)
  z=np.maximum(a-1e-6,0) if lower else np.minimum(b+1e-6,n)
  return z[ix].reshape(cnt.shape)
 return side(True),side(False)
def tighten(l,u):
 c,v,w=l.transpose(3,0,1,2);C,V,W=u.transpose(3,0,1,2)
 return np.stack([np.maximum(c,v-W),np.maximum(v,c+w),np.maximum(w,v-C)],-1),np.stack([np.minimum(C,V-w),np.minimum(V,C+W),np.minimum(W,V-c)],-1)
def region(box,g,ab=(.85,.85),ident=True,prefix=True):
 a,b=ab;g=np.asarray(g); cap=g[None,None,:,None,None];scale=1000000
 l=np.floor(box[0]/np.array([b,1-a,b,1-a])[:,None]*scale).astype('int64')
 u=np.ceil(np.minimum(cap,box[1]/np.array([a,1-b,a,1-b])[:,None])*scale).astype('int64')
 u=np.minimum(u,cap*scale)
 for j in range(len(g)):
  if j and prefix:
   l[:,:,j]=np.maximum(l[:,:,j],l[:,:,j-1]);u[:,:,j]=np.minimum(u[:,:,j],u[:,:,j-1]+(g[j]-g[j-1])*scale)
  if ident:l[:,:,j],u[:,:,j]=tighten(l[:,:,j],u[:,:,j])
 if prefix:
  for j in reversed(range(len(g)-1)):
   l[:,:,j]=np.maximum(l[:,:,j],l[:,:,j+1]-(g[j+1]-g[j])*scale);u[:,:,j]=np.minimum(u[:,:,j],u[:,:,j+1])
   if ident:l[:,:,j],u[:,:,j]=tighten(l[:,:,j],u[:,:,j])
 assert (l<=u).all(),'empty region'
 def mix(x,y):return (x[:,:,:,0,:2]+x[:,:,:,3,:2]-y[:,:,:,1,:2]-y[:,:,:,2,:2])/scale
 return mix(l,u),mix(u,l)
def bounds(cnt,g,n,ab=(.85,.85),J=360,ident=True,prefix=True):
 return tuple(x*(1e5/n) for x in region(kl_bounds(cnt,g,J),g,ab,ident,prefix))
def classify(lo,hi,delta=5,eps=50):
 limit=np.array([delta,-eps])
 return ((lo>=limit).all(-1)).astype(int)-((hi<limit).any(-1)).astype(int)
def endpt(y,fr=fractions):
 return np.where(y.any(axis=1),fr,np.inf).min(axis=-1)
def orders(dc,dv,k,ws=weights):
 mask=np.zeros(len(dc),bool);mask[np.argsort(-dv,kind='stable')[:k]]=True
 E,D=np.flatnonzero(~mask),np.flatnonzero(mask)
 for w in ws:
  score=dc+w*dv
  yield E[np.argsort(-score[E],kind='stable')[:int(k*.4)]],D[np.argsort(score[D],kind='stable')[:int(k*.4)]]
