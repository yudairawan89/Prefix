"""Run in the root of the analysis archive after prepare.py and fit.py."""
import numpy as np,lightgbm as lgb,pandas as pd,time,hashlib
from pathlib import Path
out=Path('training')
tr=np.load('train.npy',mmap_mode='r');va=np.load('val.npy',mmap_mode='r')
for t in (0,1):
 a=tr[tr[:,12]==t];b=va[va[:,12]==t]
 for y in (13,14):
  start=time.time()
  key=f'm{t}_{y}'
  print(key,'n_train',len(a),'n_validation',len(b),flush=True)
  params=dict(objective='binary',metric='binary_logloss',num_leaves=15,learning_rate=.05,min_data_in_leaf=200,max_bin=255,num_threads=6,verbosity=-1,force_col_wise=True,seed=20261227,deterministic=True)
  train=lgb.Dataset(a[:,:12].copy(),label=a[:,y].copy())
  valid=lgb.Dataset(b[:,:12].copy(),label=b[:,y].copy(),reference=train)
  vals={}
  model=lgb.train(params,train,150,valid_sets=[train,valid],valid_names=['train','validation'],callbacks=[lgb.record_evaluation(vals),lgb.log_evaluation(1)])
  history=pd.DataFrame({name:values['binary_logloss'] for name,values in vals.items()})
  history.index=np.arange(1,len(history)+1);history.index.name='round'
  history.to_csv(out/(key+'_history.csv'))
  prior=pd.read_csv(key+'.csv')
  new=history.validation.loc[prior.iteration].values
  assert np.allclose(prior.loss,new,atol=1e-11,rtol=0)
  best=int(prior.iteration.iloc[new.argmin()])
  assert prior.loc[prior.chosen,'iteration'].item()==best
  model.save_model(str(out/(key+'.txt')),num_iteration=best)
  print('checkpoint confirmed',key,best,'max error',abs(new-prior.loss).max(),'seconds',time.time()-start,flush=True)
  del model,train,valid
 del a,b
x=np.load('test.npy',mmap_mode='r')[:,:12].copy()
results=[]
for t in (0,1):
 for y in (13,14):
  key=f'm{t}_{y}'
  pred=lgb.Booster(model_file=str(out/(key+'.txt'))).predict(x,num_threads=6)
  source=Path(key+'.npy')
  original=np.load(source) if source.exists() else lgb.Booster(model_file=key+'.txt').predict(x,num_threads=6)
  err=np.max(abs(pred-original))
  print(key,len(pred),err,flush=True)
  results.append([key,len(pred),err,hashlib.sha256(pred.tobytes()).hexdigest()])
  assert err<1e-12
pd.DataFrame(results,columns=['model','n','max_absolute_difference','sha256_float64_predictions']).to_csv(out/'predictions_check.csv',index=False)
