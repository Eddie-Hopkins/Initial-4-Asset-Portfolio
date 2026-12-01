import numpy as np
from numba import njit
@njit(cache=True)
def h4(closema,volma,par):
    fast,slow,vs,vl,n=par;length=len(closema)
    ts=np.full(length,np.nan);vm=np.full(length,np.nan);out=np.full(length,np.nan)
    st=sv=at=av=wt=wv=0.;ct=cv=0;xx=n*(n*n-1)/12.
    for i in range(length):
        t=closema[i,fast]-closema[i,slow];v=np.nan
        if i>=n and volma[i,vl]>0 and volma[i-n,vl]>0 and volma[i-n,vs]>0:
            v=100*((volma[i,vs]/volma[i,vl])/(volma[i-n,vs]/volma[i-n,vl])-1)
        ts[i]=t;vm[i]=v
        # Periodic direct sums bound floating-point drift in the rolling regression.
        if i%256==0:
            st=sv=at=av=wt=wv=0.;ct=cv=0
            for j in range(max(0,i-n+1),i+1):
                weight=n-(i-j)
                if np.isfinite(ts[j]):st+=ts[j];at+=abs(ts[j]);wt+=weight*ts[j];ct+=1
                if np.isfinite(vm[j]):sv+=vm[j];av+=abs(vm[j]);wv+=weight*vm[j];cv+=1
        else:
            ot=ts[i-n] if i>=n else np.nan;ov=vm[i-n] if i>=n else np.nan
            nt=t if np.isfinite(t) else 0.;nv=v if np.isfinite(v) else 0.
            wt+=n*nt-st;wv+=n*nv-sv
            st+=nt-(ot if np.isfinite(ot) else 0.);sv+=nv-(ov if np.isfinite(ov) else 0.)
            at+=abs(nt)-(abs(ot) if np.isfinite(ot) else 0.);av+=abs(nv)-(abs(ov) if np.isfinite(ov) else 0.)
            ct+=int(np.isfinite(t))-int(np.isfinite(ot));cv+=int(np.isfinite(v))-int(np.isfinite(ov))
        if ct==n and cv==n:
            a=100*(wt-(n+1)*st/2)/xx/(at/n) if at>1e-12 else 0.
            b=100*(wv-(n+1)*sv/2)/xx/(av/n) if av>1e-12 else 0.
            out[i]=a-b
    return out
