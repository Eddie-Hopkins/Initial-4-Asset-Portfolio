import numpy as np
import pandas as pd
def rsi(close,n):
 d=close.diff();g=d.clip(lower=0);l=-d.clip(upper=0)
 def rma(s):
  a=s.dropna().copy();a.iloc[n-1]=a.iloc[:n].mean();return a.iloc[n-1:].ewm(alpha=1/n,adjust=False).mean().reindex(s.index)
 up,dn=rma(g),rma(l);return 100*up/(up+dn)
