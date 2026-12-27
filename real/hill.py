from engine import *
from bench import quality
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss
import lightgbm as lgb,hashlib
f=Path('real/hill.csv.gz')
assert hashlib.sha256(f.read_bytes()).hexdigest()=='bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f'
d=pd.read_csv(f)
print(d.segment.value_counts(),flush=True)
assert len(d)==64000 and (d.conversion<=d.visit).all()
cols=['recency','history_segment','history','mens','womens','zip_code','newbie','channel']
assert d[cols].notna().all().all()
X=pd.get_dummies(d[cols],dtype=float).to_numpy(dtype=np.float32)
Y=d[['conversion','visit']].to_numpy(int)
grp=d.segment.to_numpy()
T=(grp!='No E-Mail').astype(int)
assert 20000<sum(T==0)<22000
split=np.split(np.random.default_rng(20261227).permutation(len(T)),[32000,44800])
c=float(Path('real/choice.txt').read_text())
models=[];results=[];counts=[];loss=[];q=[]
for tag in ['Pooled','Mens E-Mail','Womens E-Mail']:
 ok=np.ones(len(T),bool) if tag=='Pooled' else (grp==tag)|(T==0)
 p=2/3 if tag=='Pooled' else .5
 train,val,test=[j[ok[j]] for j in split]
 mu=np.zeros((2,len(test),2))
 for a in [0,1]:
  it,iv,ie=[s[T[s]==a] for s in [train,val,test]]
  for sub,ix in zip(['train','val','test'],[it,iv,ie]):
   counts.append([tag,sub,a,len(ix),*Y[ix].sum(0)])
  for j in (0,1):
   params=dict(objective='binary',metric='binary_logloss',num_leaves=15,learning_rate=.05,min_data_in_leaf=200,max_bin=255,num_threads=3,verbosity=-1,force_col_wise=True,seed=20261227,deterministic=True)
   tr=lgb.Dataset(X[it],label=Y[it,j]);va=lgb.Dataset(X[iv],label=Y[iv,j],reference=tr)
   vals={}
   model=lgb.train(params,tr,150,valid_sets=[tr,va],valid_names=['train','validation'],callbacks=[lgb.record_evaluation(vals)])
   tl=vals['train']['binary_logloss'];vl=vals['validation']['binary_logloss']
   best=min([50,100,150],key=lambda b:vl[b-1])
   pred=model.predict(X[test],num_iteration=best,num_threads=3);mu[a,:,j]=pred
   y=Y[ie,j];v=pred[T[test]==a]
   models.append([tag,a,['C','V'][j],len(ie),sum(y),best,vl[best-1],log_loss(y,v),roc_auc_score(y,v),average_precision_score(y,v)])
   loss.extend([[tag,a,['C','V'][j],r+1,l,b] for r,(l,b) in enumerate(zip(tl,vl))])
 rank=(mu[1]-mu[0]).T
 q.append(quality(T[test],Y[test],mu,p,rank).assign(model=tag))
 for cap in ([.10,.05,.2] if tag=='Pooled' else [.1]):
  z=study(T[test],Y[test],mu,p,cap,tunes=(c,),abl=tag=='Pooled' and cap==.1)
  results.append(z.assign(arm=tag))
  print(tag,cap,z.groupby('method')[['C','V']].median(),flush=True)
pd.DataFrame(counts,columns='arm split treatment records conversions visits'.split()).to_csv('real/external_counts.csv',index=False)
pd.DataFrame(models,columns='arm treatment outcome n positives round validation logloss AUC AP'.split()).to_csv('real/external_models.csv',index=False)
pd.DataFrame(loss,columns='arm treatment outcome round train validation'.split()).to_csv('real/external_loss.csv',index=False)
pd.concat(results,ignore_index=True).to_csv('real/external.csv',index=False)
pd.concat(q,ignore_index=True).to_csv('real/external_quality.csv',index=False)
