import numpy as np,pyarrow as pa,pyarrow.csv as pc, pandas as pd
from pathlib import Path
keys=['f'+str(i) for i in range(12)]+['treatment','conversion','visit','exposure']
a=np.empty((13979592,16),np.float32); i=0
for b in pc.open_csv('criteo.csv.gz',read_options=pc.ReadOptions(block_size=8<<20),convert_options=pc.ConvertOptions(column_types={k:pa.float32() for k in keys})):
 assert b.schema.names==keys
 for j in range(16):a[i:i+len(b),j]=b.column(j).to_numpy()
 i+=len(b)
assert i==len(a) and np.isfinite(a).all() and (a[:,13]<=a[:,14]).all()
idx=np.random.default_rng(20261227).permutation(len(a))
out=[]
for name,ix in zip(['train','val','test'],np.split(idx,[6989796,9785714])):
 x=a[ix];np.save(name,x);print(name,x[:,12:].sum(axis=0,dtype='float64'),flush=True)
 joint=pd.DataFrame(x[:,12:].astype(int),columns=keys[12:]).value_counts().rename('count').reset_index()
 joint['split']=name;out.append(joint)
pd.concat(out).to_csv('joint.csv',index=False)
