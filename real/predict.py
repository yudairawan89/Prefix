import numpy as np,lightgbm as lgb
X=np.load('val.npy',mmap_mode='r')[:,:12].copy()
for t in [0,1]:
 for y in (13,14):
  k=f'm{t}_{y}'
  np.save('real/val'+k,lgb.Booster(model_file=k+'.txt').predict(X,num_threads=4))
  print(k,flush=True)
