"""Additional rankings. All geometry and model sizes are fixed in advance."""
from pathlib import Path
import sys,numpy as np,time
def fit(name,seed):
 tr=np.load('train.npy',mmap_mode='r')
 it=np.random.default_rng(seed).choice(len(tr),200000,replace=False)
 fit=tr[it];del tr
 T=fit[:,12].astype(int);X=fit[:,:12].copy()
 out=np.load('test.npy',mmap_mode='r')[:,:12].copy()
 score=[]
 for j in [13,14]:
  y=fit[:,j].astype(float)
  if name=='CF':
   from econml.grf import CausalForest
   mod=CausalForest(n_estimators=48,criterion='het',max_depth=7,min_samples_leaf=200,max_features=6,max_samples=.4,honest=True,inference=False,n_jobs=3,random_state=seed)
   mod.fit(X,T.reshape(-1,1),y)
   v=np.concatenate([mod.predict(batch).ravel() for batch in np.array_split(out,32)])
  else:
   v=0
   for arm in [0,1]:
    if name=='LGB':
     import lightgbm as lgb
     mod=lgb.train(dict(objective='binary',num_leaves=15,min_data_in_leaf=200,learning_rate=.05,seed=seed,verbosity=-1,force_col_wise=True,deterministic=True,num_threads=4),lgb.Dataset(X[T==arm],label=y[T==arm]),50)
     p=mod.predict(out,num_threads=4)
    else:
     if name=='XGB':
      from xgboost import XGBClassifier
      mod=XGBClassifier(n_estimators=50,max_depth=4,learning_rate=.05,tree_method='hist',random_state=seed,n_jobs=4)
     if name=='CAT':
      from catboost import CatBoostClassifier
      mod=CatBoostClassifier(iterations=50,depth=4,learning_rate=.05,random_seed=seed,verbose=False,allow_writing_files=False,thread_count=4)
     if name=='RF':
      from sklearn.ensemble import RandomForestClassifier
      mod=RandomForestClassifier(n_estimators=50,max_depth=7,min_samples_leaf=200,max_features=6,random_state=seed,n_jobs=4)
     mod.fit(X[T==arm],y[T==arm])
     p=mod.predict_proba(out)[:,1].astype(float)
    v=v+(2*arm-1)*p
  assert np.isfinite(v).all()
  score.append(v)
  print(name,seed,j,v.mean(),flush=True)
 np.save(f'real/{name}_{seed}.npy',np.vstack(score))
if __name__=='__main__':
 for name in sys.argv[1:]:
  for seed in [20261229,20261230,20261231]:fit(name,seed)
