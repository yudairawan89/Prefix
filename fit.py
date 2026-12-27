import numpy as np,lightgbm as lgb,pandas as pd,time
from pathlib import Path
tr=np.load('train.npy',mmap_mode='r');va=np.load('val.npy',mmap_mode='r')
for t in (0,1):
 a=tr[tr[:,12]==t];b=va[va[:,12]==t]
 for y in (13,14):
  start=time.time()
  key=f'm{t}_{y}'
  params=dict(objective='binary',metric='binary_logloss',num_leaves=15,learning_rate=.05,min_data_in_leaf=200,max_bin=255,num_threads=6,verbosity=-1,force_col_wise=True,seed=20261227,deterministic=True)
  train=lgb.Dataset(a[:,:12].copy(),label=a[:,y].copy())
  valid=lgb.Dataset(b[:,:12].copy(),label=b[:,y].copy(),reference=train)
  vals={}
  model=lgb.train(params,train,150,valid_sets=[valid],callbacks=[lgb.record_evaluation(vals),lgb.log_evaluation(50)])
  loss=np.array(vals['valid_0']['binary_logloss'])
  options=[50,100,150];best=min(options,key=lambda j:loss[j-1])
  print(key,loss[np.array(options)-1],best,time.time()-start,flush=True)
  model.save_model(key+'.txt',num_iteration=best)
  pd.DataFrame({'iteration':options,'loss':loss[np.array(options)-1],'chosen':np.array(options)==best}).to_csv(key+'.csv',index=False)
  del model,train,valid
 del a,b
x=np.load('test.npy',mmap_mode='r')[:,:12].copy()
for t in (0,1):
 for y in (13,14):
  key=f'm{t}_{y}'; pred=lgb.Booster(model_file=key+'.txt').predict(x,num_threads=6)
  np.save(key,pred);print(key,pred.mean(),flush=True)
