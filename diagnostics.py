import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
tr=np.load('train.npy',mmap_mode='r')
te=np.load('test.npy',mmap_mode='r')
s=StandardScaler().fit(tr[:,:12])
m=LogisticRegression(max_iter=300,C=1,tol=1e-7).fit(s.transform(tr[:,:12].astype(float)),tr[:,12])
print('AUC',roc_auc_score(te[:,12],m.decision_function(s.transform(te[:,:12].astype(float)))),flush=True)
rows=[]
for j in range(12):
 x=te[:,j]; bounds=np.unique(np.quantile(x,np.arange(1,10)/10)); b=np.searchsorted(bounds,x)
 for i in np.unique(b):
  t=te[b==i,12]; rows.append((j,i,len(t),t.mean(dtype=float)))
df=pd.DataFrame(rows,columns=['feature','bin','n','p']);df.to_csv('bins.csv',index=False)
print(df.sort_values('p').iloc[[0,-1]])
def hashes(a):return pd.util.hash_pandas_object(pd.DataFrame(a[:,:12]),index=False).values
a=hashes(tr);b=hashes(te)
print('shared_hash',np.isin(b,a).sum(), 'unique test',len(np.unique(b)))
