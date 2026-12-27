"""Evaluation on the observed arm only. Test labels do not select a model."""
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
root=Path("training")
tr=np.load('train.npy',mmap_mode='r')
te=np.load('test.npy',mmap_mode='r')
def hashes(a):
 return pd.util.hash_pandas_object(pd.DataFrame(a[:,:12]),index=False).values
shared=np.isin(hashes(te),hashes(tr))
assert shared.sum()==684398
scores=[];cal=[]
for t in [0,1]:
 arm=te[:,12]==t
 for y in (13,14):
  key=f'm{t}_{y}'
  y0=te[arm,y].astype(int)
  f=Path(key+'.npy')
  if f.exists():
   p0=np.load(f)[arm]
  else:
   import lightgbm as lgb
   p0=lgb.Booster(model_file=key+'.txt').predict(te[arm,:12].copy(),num_threads=6)
  for kind,mask in [('full',np.ones(len(y0),bool)),('unseen',~shared[arm]),('shared',shared[arm])]:
   p=p0[mask];z=y0[mask]
   loss=log_loss(z,p)
   base=log_loss(z,np.full(len(z),tr[tr[:,12]==t,y].mean(dtype=float)))
   au=roc_auc_score(z,p);ap=average_precision_score(z,p)
   scores.append([key,kind,len(z),z.sum(),z.mean(),p.mean(),au,ap,loss,base,1-loss/base,np.mean((p-z)**2)])
   if kind!='full':continue
   # One threshold per distinct probability, preserving ties.
   index=np.argsort(-p,kind='stable')
   end=np.r_[np.flatnonzero(np.diff(p[index])),len(p)-1]
   tp=z[index].cumsum()[end]
   fp=end+1-tp
   # For the plots, all rate changes are preserved for precision-recall:
   # retain endpoints of each constant-TP segment and every positive jump.
   idx=np.flatnonzero(np.r_[True,np.diff(tp)>0]|np.r_[np.diff(tp)>0,True])
   pd.DataFrame(dict(threshold=p[index[end[idx]]],tp=tp[idx],fp=fp[idx])).to_csv(root/(key+'_curve.csv'),index=False)
   fpr=np.r_[0,fp[idx]/fp[-1]];tpr=np.r_[0,tp[idx]/tp[-1]]
   assert abs(np.trapezoid(tpr,fpr)-au)<1e-10
   assert abs(np.sum(np.diff(tpr)*tp[idx]/(tp[idx]+fp[idx]))-ap)<1e-10
   cuts=np.unique(np.quantile(p,[.10,.20,.30,.40,.50,.60,.70,.80,.90,.95,.98,.99,.995,.999]))
   groups=np.searchsorted(cuts,p)
   for b in np.unique(groups):
    selected=groups==b
    cal.append([key,b,selected.sum(),z[selected].sum(),p[selected].mean(),z[selected].mean()])
   print(key,len(z),au,ap,'thresholds',len(idx),flush=True)
pd.DataFrame(scores,columns='model group n positives prevalence predicted roc_auc ap logloss constant_loss loss_reduction brier'.split()).to_csv(root/'test_metrics.csv',index=False)
pd.DataFrame(cal,columns='model bin n positives mean_predicted observed_rate'.split()).to_csv(root/'calibration.csv',index=False)
