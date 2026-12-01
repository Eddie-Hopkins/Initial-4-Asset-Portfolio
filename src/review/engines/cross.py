import numpy as np
from numba import njit,prange
@njit(cache=True)
def replay(op,cl,abc,gate,en,ex,kind,years,first,fee,tick,target=100000.,details=False,annual=252.,duration=None):
 # kind 0 baseline, 1 ribbon, 2 cross, 3 volume, 4 TCVD.
 n=len(cl);legs=4 if kind==1 else en.shape[1]
 q=np.zeros(legs);cost=np.zeros(legs);ef=np.zeros(legs);ei=np.zeros(legs,np.int64)
 pending=np.zeros(legs,np.bool_);exitp=pending.copy();cash=1000000.;last=peak=1000000.
 ss=down=deploy=dd=ddp=0.;gw=gl=fees=0.;wins=losses=trades=cuts=rejects=entries=0
 armed=pb=pe=False;hist=np.empty((n,4)) if details else np.empty((0,4));log=np.empty((n*4,7)) if details else np.empty((0,7))
 for i in range(n):
  if i<first:
   if details:hist[i]=np.array([1000000.,1000000.,0.,0.])
   continue
  for j in range(legs):
   if exitp[j] and q[j]>0:
    value=q[j]*(op[i]-tick);f=value*fee;p=value-f-cost[j]-ef[j];cash+=value-f;fees+=f
    if details:log[trades]=np.array([ei[j],i,j,cost[j],p,q[j],0.])
    trades+=1;wins+=p>1e-8;losses+=p< -1e-8;gw+=max(p,0.);gl+=max(-p,0.);q[j]=cost[j]=ef[j]=0.
  count=0
  for j in range(legs):count+=pending[j] and q[j]==0
  size=min(target/legs,max(0.,cash)/(max(count,1)*(1+fee)))
  for j in range(legs):
   if pending[j] and q[j]==0:
    if size<1e-8:rejects+=1
    else:
     cuts+=size<target/legs-1e-7;ef[j]=size*fee;fees+=ef[j];cash-=size+ef[j];cost[j]=size;q[j]=size/(op[i]+tick);ei[j]=i;entries+=1
  pending[:]=False;exitp[:]=False
  if kind==1:
   a,b,c=abc[i];active=0
   for j in range(legs):active+=q[j]>0
   bull=a>b and b>c and gate[i];bear=a<b and b<c
   armed=(armed and active>0) or (active>0 and cl[i]<b)
   if active>0 and bear and not pe:
    for j in range(legs):
     if q[j]>0:
      value=q[j]*(cl[i]-tick);f=value*fee;p=value-f-cost[j]-ef[j];cash+=value-f;fees+=f
      if details:log[trades]=np.array([ei[j],i,j,cost[j],p,q[j],1.])
      trades+=1;wins+=p>1e-8;losses+=p< -1e-8;gw+=max(p,0.);gl+=max(-p,0.);q[j]=cost[j]=ef[j]=0.
    armed=False
   initial=active==0 and bull and not pb and not bear
   adding=active>0 and active<4 and armed and cl[i]>b and bull and not bear
   if initial or adding:
    for j in range(legs):
     if q[j]==0:pending[j]=True;break
    armed=False
   pb=bull;pe=bear
  else:
   for j in range(legs):
    if q[j]>0 and ex[i,j]:exitp[j]=True
    elif q[j]==0 and en[i,j] and gate[i]:pending[j]=True
  equity=cash;dep=0.;exposure=0.
  for j in range(legs):equity+=q[j]*cl[i];dep+=cost[j];exposure+=q[j]*cl[i]
  r=(equity-last)/1000000.;ss+=r*r;down+=min(r,0.)**2;peak=max(peak,equity);dd=max(dd,peak-equity);ddp=max(ddp,100*(peak-equity)/peak);deploy+=dep*(duration[i] if duration is not None else 1.);last=equity
  if details:hist[i]=np.array([equity,cash,dep,exposure])
 periods=np.sum(duration[first:]) if duration is not None else n-first;profit=last-1000000.;mean=profit/1000000./periods;sd=np.sqrt(max(0.,(ss-periods*mean*mean)/max(1,periods-1)))
 sh=mean/sd*np.sqrt(annual) if sd>0 else np.nan;so=mean/np.sqrt(down/periods)*np.sqrt(annual) if down>0 else np.nan
 metrics=np.array([profit,sh,so,gw/gl if gl>0 else np.inf,ddp,dd,100*deploy/periods/1000000.,100*profit/years/(deploy/periods) if deploy>0 else np.nan,trades,wins,losses,gw,gl,cuts,rejects,fees,entries])
 return metrics,hist,log[:trades] if details else log
