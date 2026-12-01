from .fixed import *
@njit(cache=True)
def signal_replay(op,hi,cl,atr,en,ex,first,dur,tick,an,mq,details=False):
    n=len(cl);cash=CAP;q=cost=ep=0.;at=0;highest=stop=np.nan
    pending=exitp=False;last=peak=CAP;dd=ss=expsum=peakexp=fees=0.;entries=closed=0;mincash=CAP
    hist=np.empty((n-first,8)) if details else np.empty((0,8));log=np.empty((n-first,8)) if details else np.empty((0,8));mult=mq/4.
    for i in range(first,n):
        ec=xc=real=fb=0.;entered=False
        if exitp and q>0:
            fill=np.floor(op[i]/tick+.5)*tick-tick;value=q*fill;fee=value*FEE;real=value-fee-cost*(1+FEE)
            cash+=value-fee;fees+=fee;fb+=fee;xc=1
            if details:log[closed]=np.array([at,i,1,ep,fill,q,cost,real])
            closed+=1;q=cost=0.;highest=stop=np.nan
        exitp=False
        if pending and q==0:
            ep=np.floor(op[i]/tick+.5)*tick+tick;q=BUDGET/ep;cost=BUDGET;at=i
            cash-=BUDGET*(1+FEE);fees+=BUDGET*FEE;fb+=BUDGET*FEE;entries+=1;ec=1;entered=True
        pending=False
        if q>0:
            if entered:
                highest=max(ep,hi[i]);stop=max(ep-mult*atr[i-1,an],highest-mult*atr[i,an])
            else:highest=max(highest,hi[i]);stop=max(stop,highest-mult*atr[i,an])
            if ex[i] or np.round(cl[i],9)<np.round(stop,9):exitp=True
        elif en[i] and np.isfinite(atr[i,an]):pending=True
        exposure=q*cl[i];eq=cash+exposure;r=(eq-last)/CAP;ss+=r*r;last=eq;peak=max(peak,eq);dd=max(dd,peak-eq)
        expsum+=exposure*dur[i];peakexp=max(peakexp,exposure);mincash=min(mincash,cash)
        if details:hist[i-first]=np.array([eq,cash,cost,exposure,ec,xc,real,fb])
    weeks=dur[first:].sum();years=weeks/52.;profit=last-CAP;mu=profit/CAP/weeks;sd=np.sqrt(max(0.,(ss-weeks*mu*mu)/(weeks-1)))
    sh=mu/sd*np.sqrt(52) if sd>1e-15 else np.nan
    return np.array([profit,sh,entries/years,closed/years,dd,expsum/weeks/BUDGET*100,peakexp/BUDGET*100,entries,closed,fees,mincash,0]),hist,log[:closed] if details else log

@njit(parallel=True,cache=True)
def signal_batch(op,hi,cl,atr,signals,first,dur,tick,params):
    out=np.empty((len(params),12));ex=np.zeros(len(cl),np.bool_)
    for i in prange(len(params)):
        sid,an,mq=params[i];out[i]=signal_replay(op,hi,cl,atr,signals[sid],ex,first,dur,tick,an,mq)[0]
    return out

class MSA:
    def __init__(self,data):
        self.d=data;self.signal_cache={};self.momentum_cache={};self.periods={};self.caches={}
    def momentum(self,rt,n):
        key=(rt,n)
        if key not in self.momentum_cache:
            c=self.d.d.close
            ref=c.rolling(n).mean() if rt==0 else c.ewm(span=n,adjust=False).mean()
            self.momentum_cache[key]=100*(c/ref.shift()-1)
        return self.momentum_cache[key]
    def signal(self,p):
        rt,n,mt,m,an,q=map(int,p);key=(rt,n,mt,m)
        if key not in self.signal_cache:
            mom=self.momentum(rt,n)
            center=mom.rolling(m).mean() if mt==0 else mom.ewm(span=m,adjust=False).mean()
            en=((mom>center)&(mom.shift()<=center.shift())).fillna(False).to_numpy(copy=True)
            if m==1:en[:]=False
            self.signal_cache[key]=en
        return self.signal_cache[key]
    def context(self,period):
        if period not in self.periods:
            st,en=self.d.window(False,period);a=self.d.args(0,'SMA',st,en);n=len(a[0]);first=a[9]
            dates=self.d.d.index[first:n];cal=pd.date_range(dates[0],dates[-1],freq='W-FRI',name='date')
            self.periods[period]=(a,dates,cal)
        return self.periods[period]
    def evaluate(self,pars,period):
        cache=self.caches.setdefault(period,{});pars=[tuple(map(int,p)) for p in pars];missing=sorted(set(pars)-cache.keys())
        a,dates,cal=self.context(period);n=len(a[0])
        for j in range(0,len(missing),4000):
            chunk=missing[j:j+4000];keys=sorted(set(p[:4] for p in chunk));lookup={k:i for i,k in enumerate(keys)}
            signals=np.array([self.signal((*k,14,4))[:n] for k in keys]);pp=np.array([(lookup[p[:4]],p[4],p[5]) for p in chunk],np.int64)
            vals=signal_batch(a[0],a[1],a[2],a[5],signals,a[9],a[10],a[11],pp)
            cache.update(zip(chunk,vals))
        return np.array([cache[p] for p in pars])
    def raw(self,p,period):
        a,dates,cal=self.context(period);n=len(a[0]);ex=np.zeros(n,bool)
        met,h,t=signal_replay(a[0],a[1],a[2],a[5],self.signal(p)[:n],ex,a[9],a[10],a[11],int(p[4]),int(p[5]),True)
        return met,h,t,dates,cal
    def detail(self,p,period):
        met,h,t,dates,cal=self.raw(p,period)
        c=pd.DataFrame(h,index=dates,columns=['equity','cash','deployed','exposure','entries','closed','realized','fees'])
        flows=c[['entries','closed','realized','fees']].reindex(cal).fillna(0);c=c.reindex(cal).ffill();c[flows.columns]=flows
        tr=pd.DataFrame(t,columns=['entry_i','exit_i','slot','entry_price','exit_price','quantity','entry_cost','net_pnl'])
        for k in ['entry','exit']:tr[k+'_date']=[str(self.d.d.index[int(i)].date()) for i in tr[k+'_i']]
        stats=metrics(c,tr)
        np.testing.assert_allclose([stats[k] for k in MET[:5]],met[:5],atol=1e-6,rtol=1e-9,equal_nan=True)
        assert c.deployed.max()<=BUDGET+1e-6 and c.cash.min()>0
        np.testing.assert_allclose(c.equity,c.cash+c.exposure,atol=1e-6)
        return stats,c,tr

def msa_neighbors(p):
    bounds=[(0,1),(1,75),(0,1),(1,85),(2,60),(1,20)];out={tuple(p)}
    # Types remain fixed: neighbors vary numeric parameters, not categorical choices.
    for j in [1,3,4,5]:
        for step in ([-2,-1,1,2] if j!=5 else [-1,1]):
            q=list(p);q[j]+=step
            if bounds[j][0]<=q[j]<=bounds[j][1]:out.add(tuple(q))
    return sorted(out)

def tc_neighbors(p):
    bounds=[(1,35),(25,85),(1,35),(25,85),(2,85)];out={tuple(p)}
    for j in range(5):
        for step in [-2,-1,1,2]:
            q=list(p);q[j]+=step
            if bounds[j][0]<=q[j]<=bounds[j][1] and q[0]<q[1] and q[2]<q[3]:out.add(tuple(q))
    return sorted(out)
