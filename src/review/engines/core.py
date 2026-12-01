import numpy as np
import pandas as pd
from numba import njit,prange
from .tcvd import h4
def ma_matrix(x,maxn,typ='SMA',reset=None,mask_ema=False):
 x=pd.Series(np.asarray(x,float));out=np.full((len(x),maxn+1),np.nan)
 groups=np.cumsum(reset) if reset is not None else np.zeros(len(x),int)
 for n in range(1,maxn+1):
  if typ=='SMA':out[:,n]=x.groupby(groups).transform(lambda s:s.rolling(n).mean())
  else:
   def ema(s):
    if mask_ema:
     return s.ewm(span=n,adjust=False).mean().where(np.arange(len(s))>=n-1)
    # TradingView built-in EMA is SMA-seeded; verified from daily exported EMA50/200.
    z=s.copy()
    if len(z)<n:return z*np.nan
    z.iloc[:n-1]=np.nan;z.iloc[n-1]=s.iloc[:n].mean()
    return z.ewm(span=n,adjust=False).mean()
   out[:,n]=x.groupby(groups).transform(ema)
 return out

@njit(cache=True)
def signals(cl,op,cm,vm,zs,rs,par,kind):
 n=len(cl);legs=3 if kind==2 else (len(par)-2 if kind==3 else 1)
 en=np.zeros((n,legs),np.bool_);ex=en.copy();abc=np.full((n,3),np.nan)
 if kind in (1,2):
  for k in range(3):abc[:,k]=cm[:,par[k]]
 if kind==0:
  for i in range(1,n):en[i,0]=cl[i]>cm[i,200] and cl[i-1]<=cm[i-1,200];ex[i,0]=cl[i]<cm[i,200]
 elif kind==2:
  x=np.array([0,0,1]);y=np.array([1,2,2])
  for i in range(1,n):
   for j in range(3):
    en[i,j]=abc[i,x[j]]>abc[i,y[j]] and abc[i-1,x[j]]<=abc[i-1,y[j]] and np.isfinite(abc[i,2])
    ex[i,j]=abc[i,x[j]]<abc[i,y[j]] and abc[i-1,x[j]]>=abc[i-1,y[j]]
 elif kind==3:
  for i in range(n):
   for j in range(legs):
    en[i,j]=zs[i,par[j]]>1 and cl[i]>op[i] and rs[i,par[-2]]>par[-1]
    ex[i,j]=zs[i,par[j]]>2 and cl[i]<op[i]
 elif kind==4:
  h=h4(cm,vm,par)
  for i in range(1,n):en[i,0]=h[i]>0 and h[i-1]<=0 and cm[i,par[0]]>cm[i,par[1]];ex[i,0]=h[i]<0 and h[i-1]>=0
 return abc,en,ex
