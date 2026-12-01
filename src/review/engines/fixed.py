from pathlib import Path
import json,hashlib,itertools
import numpy as np
import pandas as pd
from numba import njit,prange
from .tcvd import h4
from . import core as dc,volume as vc
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results'/'replay'
CAP=1e6;BUDGET=1e5;FEE=.001;END='2026-11-13'
START=dict(SPX='1928-01-01',XAUUSD='1970-01-01',NDX='1985-02-01',XOM='1962-01-05')
MET=['net_profit','sharpe','entries_per_year','closed_per_year','max_dd_usd','avg_exposure_pct','peak_exposure_pct','entries','closed','fees','min_cash','rejected']
VSTART=dict(SPX='1953-05-15',XAUUSD='2009-07-31',NDX='2002-02-15',XOM='1965-05-14')
for sub in ['inputs','curves','trades']:(OUT/sub).mkdir(parents=True,exist_ok=True)
def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')

class Data:
    def __init__(self,asset,msa=False):
        self.asset=asset;self.tick=.001 if asset=='XAUUSD' else .01
        src=ROOT/'data/market'/f'{asset}.csv'
        raw=pd.read_csv(src);dt=pd.to_datetime(raw.time,unit='s',utc=True).dt.tz_localize(None)
        dt+=pd.to_timedelta(dt.dt.weekday.eq(6).astype(int),unit='D')
        raw.index=pd.DatetimeIndex(dt.dt.to_period('W-SUN').dt.start_time+pd.Timedelta(days=4),name='date')
        raw=raw.loc[:END].copy();self.d=raw
        assert raw.index.is_unique and raw.index.is_monotonic_increasing
        self.op,self.hi,self.lo,self.cl=raw[['open','high','low','close']].to_numpy(float).T
        assert np.isfinite(raw[['open','high','low','close']]).all().all()
        self.source=dict(asset=asset,source=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),requested_start=START[asset],first_label=str(raw.loc[START[asset]:].index[0].date()),cutoff=END)
        raw.to_csv(OUT/'inputs'/f'{asset}_{"msa" if msa else "canonical"}.csv')
        dump(OUT/'inputs'/f'{asset}_{"msa" if msa else "canonical"}_source.json',self.source)
        self.sma=dc.ma_matrix(raw.close,250)
        # TradingView ta.ema uses first observation recursion; mask immature warmup.
        self.ema=dc.ma_matrix(raw.close,175,'EMA',mask_ema=True)
        reset=raw.index.to_series().diff().dt.days.gt(8).to_numpy()
        self.crossma=dc.ma_matrix(raw.close,175,'SMA',reset)
        prev=raw.close.shift();tr=pd.concat([raw.high-raw.low,(raw.high-prev).abs(),(raw.low-prev).abs()],axis=1).max(axis=1)
        self.vm=dc.ma_matrix(100*tr/prev.abs(),250)
        td=raw.loc['1928-01-06':] if asset=='SPX' else raw
        groups=td.index.to_series().diff().dt.days.gt(8).cumsum();run=td.groupby(groups).cumcount()+1
        ti=int(np.flatnonzero(run.to_numpy()>=12)[0])-11
        self.tcoffset=int(raw.index.get_loc(td.index[ti]));td=td.iloc[ti:]
        self.tcma=dc.ma_matrix(td.close,250)
        tp=td.close.shift();tt=pd.concat([td.high-td.low,(td.high-tp).abs(),(td.low-tp).abs()],axis=1).max(axis=1)
        self.tcvm=dc.ma_matrix(100*tt/tp.abs(),250)
        self.atr=np.full((len(raw),176),np.nan)
        for k in range(1,176):
            a=tr.copy();a.iloc[:k-1]=np.nan;a.iloc[k-1]=tr.iloc[:k].mean()
            self.atr[:,k]=a.iloc[k-1:].ewm(alpha=1/k,adjust=False).mean().reindex(raw.index)
        self.gates=np.ones((len(raw),151),bool)
        if asset=='XAUUSD':
            spath=ROOT/'data/market/SPX.csv';sp=pd.read_csv(spath)
            sd=pd.to_datetime(sp.time,unit='s',utc=True).dt.tz_localize(None);sd+=pd.to_timedelta(sd.dt.weekday.eq(6).astype(int),unit='D')
            sp.index=sd.dt.to_period('W-SUN').dt.start_time+pd.Timedelta(days=4)
            ratio=raw.close/sp.close.reindex(raw.index);v=ratio.dropna();groups=v.index.to_series().diff().dt.days.gt(21).cumsum()
            for k in range(25,151):self.gates[:,k]=(ratio>v.groupby(groups).transform(lambda z:z.rolling(k).mean()).reindex(raw.index))
            # Gold Cross retained this dedicated price gate in the prior canonical study.
            self.gates &= (self.cl>self.crossma[:,52])[:,None]
        self.zs=np.full((len(raw),176),np.nan);self.rs=np.full((len(raw),105),np.nan)
        if 'Volume' in raw:
            vv=raw.Volume.dropna()
            for k in range(2,176):
                mean=vv.rolling(k).mean().shift();sd=vv.rolling(k).std(ddof=0).shift()
                self.zs[:,k]=((vv-mean)/sd.where(sd>0)).reindex(raw.index)
            for k in range(2,105):self.rs[:,k]=vc.rsi(raw.close,k)
        self.rs[:,0]=100

    def window(self,volume=False,period='IS'):
        st=VSTART[self.asset] if volume else START[self.asset]
        train='2018-12-31' if volume and self.asset=='XAUUSD' else '2014-12-31'
        late='2019-01-01' if volume and self.asset=='XAUUSD' else '2015-01-01'
        return (late,END) if period=='OOS' else (st,train if period=='IS' else END)

    def args(self,kind,typ,start,end):
        n=int(self.d.index.searchsorted(end,side='right'));offset=self.tcoffset if kind==4 else 0;first=int(self.d.index.searchsorted(start))-offset
        dates=self.d.index[offset:n];dur=np.r_[np.diff(dates.values).astype('timedelta64[D]').astype(int)//7,1].astype(np.int64)
        ma=self.crossma if kind==2 else self.ema if typ=='EMA' else self.sma
        if kind==4:ma=self.tcma[:n-offset];vm=self.tcvm[:n-offset]
        else:ma=ma[offset:n];vm=self.vm[offset:n]
        return (self.op[offset:n],self.hi[offset:n],self.cl[offset:n],ma,vm,self.atr[offset:n],self.zs[offset:n],self.rs[offset:n],self.gates[offset:n],first,dur,self.tick,kind)

    def evaluate(self,pars,kind,typ,start,end):
        return batch(*self.args(kind,typ,start,end),np.array(pars,np.int64))

    def detail(self,p,kind,typ,start,end):
        args=self.args(kind,typ,start,end);m,h,t=replay(*args,np.array(p,np.int64),True)
        first=args[9];n=len(args[0]);offset=self.tcoffset if kind==4 else 0;ix=self.d.index[first+offset:n+offset];calendar=pd.date_range(ix[0],ix[-1],freq='W-FRI',name='date')
        curve=pd.DataFrame(h,index=ix,columns=['equity','cash','deployed','exposure','entries','closed','realized','fees'])
        flows=curve[['entries','closed','realized','fees']].reindex(calendar).fillna(0)
        curve=curve.reindex(calendar).ffill();curve[flows.columns]=flows
        trades=pd.DataFrame(t,columns=['entry_i','exit_i','slot','entry_price','exit_price','quantity','entry_cost','net_pnl'])
        for which in ['entry','exit']:trades[which+'_date']=[str(self.d.index[int(i)+offset].date()) for i in trades[which+'_i']]
        stats=metrics(curve,trades)
        np.testing.assert_allclose([stats[k] for k in ['net_profit','sharpe','entries_per_year','closed_per_year','max_dd_usd']],m[:5],rtol=1e-8,atol=1e-7,equal_nan=True)
        assert m[11]==0 and curve.cash.min()>=0
        assert curve.deployed.max()<=BUDGET+1e-6
        np.testing.assert_allclose(curve.equity,curve.cash+curve.exposure,rtol=1e-12,atol=1e-6)
        np.testing.assert_allclose(curve.equity,CAP+curve.realized.cumsum()+curve.exposure-curve.deployed*(1+FEE),rtol=1e-10,atol=1e-5)
        if len(trades):np.testing.assert_allclose(trades.entry_cost,BUDGET/(3 if kind==2 else 1))
        return stats,curve,trades

@njit(cache=True)
def replay(op,hi,cl,ma,vm,atr,zs,rs,gates,first,dur,tick,kind,p,details=False):
    n=len(cl);legs=3 if kind==2 else 1;size=BUDGET/legs
    en=np.zeros((n,legs),np.bool_);ex=en.copy()
    mult=0.;an=14
    if kind==0 or kind==5:
        k,an,mq,lag=p;mult=mq/4.
        for i in range(max(1,lag+1),n):
            # kind 5 is the archived rounded momentum-ratio comparison.
            now=np.round(cl[i],9)-np.round(ma[i-lag,k],9);prior=np.round(cl[i-1],9)-np.round(ma[i-1-lag,k],9)
            if kind==5:
                now=np.round(100*(cl[i]/ma[i-lag,k]-1),9);prior=np.round(100*(cl[i-1]/ma[i-1-lag,k]-1),9)
            en[i,0]=now>0 and prior<=0 and (mult==0 or np.isfinite(atr[i,an]))
            ex[i,0]=now<0
    elif kind==2:
        xx=np.array([0,0,1]);yy=np.array([1,2,2])
        for i in range(1,n):
            for j in range(3):
                a=p[xx[j]];b=p[yy[j]]
                en[i,j]=ma[i,a]>ma[i,b] and ma[i-1,a]<=ma[i-1,b] and np.isfinite(ma[i,p[2]]) and gates[i,p[3]]
                ex[i,j]=ma[i,a]<ma[i,b] and ma[i-1,a]>=ma[i-1,b]
    elif kind==4:
        h=h4(ma,vm,p)
        for i in range(1,n):en[i,0]=h[i]>0 and h[i-1]<=0 and ma[i,p[0]]>ma[i,p[1]];ex[i,0]=h[i]<0 and h[i-1]>=0
    elif kind==3:
        for i in range(n):en[i,0]=zs[i,p[0]]>p[3]/4. and cl[i]>op[i] and rs[i,p[1]]>p[2];ex[i,0]=zs[i,p[0]]>p[4]/4. and cl[i]<op[i]
    cash=CAP;last=peak=CAP;dd=ss=exp_sum=peak_exp=fees=0.;entries=closed=rejected=0;mincash=CAP
    q=np.zeros(legs);ep=q.copy();cost=q.copy();at=np.zeros(legs,np.int64);stop=np.full(legs,np.nan);highest=stop.copy()
    pending=np.zeros(legs,np.bool_);exitp=pending.copy()
    hist=np.empty((n-first,8)) if details else np.empty((0,8));log=np.empty(((n-first)*legs,8)) if details else np.empty((0,8))
    for i in range(first,n):
        ec=xc=real=fbar=0.
        for j in range(legs):
            entered=False
            if exitp[j] and q[j]>0:
                base=np.floor(op[i]/tick+.5)*tick if kind in (0,5) else op[i]
                fill=base-tick;value=q[j]*fill;fee=value*FEE;pnl=value-fee-cost[j]*(1+FEE)
                cash+=value-fee;fees+=fee;fbar+=fee;real+=pnl;xc+=1
                if details:log[closed]=np.array([at[j],i,j+1,ep[j],fill,q[j],cost[j],pnl])
                closed+=1;q[j]=cost[j]=0.;stop[j]=highest[j]=np.nan
            exitp[j]=False
            if pending[j] and q[j]==0:
                if cash+1e-8>=size*(1+FEE):
                    base=np.floor(op[i]/tick+.5)*tick if kind in (0,5) else op[i]
                    ep[j]=base+tick;q[j]=size/ep[j];cost[j]=size;at[j]=i;cash-=size*(1+FEE);fees+=size*FEE;fbar+=size*FEE;entries+=1;ec+=1;entered=True
                else:rejected+=1
            pending[j]=False
            if q[j]>0:
                hit=False
                if mult>0:
                    if entered:
                        highest[j]=max(ep[j],hi[i]);stop[j]=max(ep[j]-mult*atr[i-1,an],highest[j]-mult*atr[i,an])
                    else:highest[j]=max(highest[j],hi[i]);stop[j]=max(stop[j],highest[j]-mult*atr[i,an])
                    hit=np.round(cl[i],9)<np.round(stop[j],9)
                if ex[i,j] or hit:exitp[j]=True
            elif en[i,j]:pending[j]=True
        exposure=np.sum(q)*cl[i];eq=cash+exposure;r=(eq-last)/CAP;ss+=r*r;last=eq;peak=max(peak,eq);dd=max(dd,peak-eq)
        exp_sum+=exposure*dur[i];peak_exp=max(peak_exp,exposure);mincash=min(mincash,cash)
        if details:hist[i-first]=np.array([eq,cash,np.sum(cost),exposure,ec,xc,real,fbar])
    weeks=np.sum(dur[first:]);years=weeks/52.;profit=last-CAP;mu=profit/CAP/weeks;sd=np.sqrt(max(0.,(ss-weeks*mu*mu)/(weeks-1)))
    sh=mu/sd*np.sqrt(52.) if sd>1e-15 else np.nan
    m=np.array([profit,sh,entries/years,closed/years,dd,exp_sum/weeks/BUDGET*100,peak_exp/BUDGET*100,entries,closed,fees,mincash,rejected])
    return m,hist,log[:closed] if details else log

@njit(parallel=True,cache=True)
def batch(op,hi,cl,ma,vm,atr,zs,rs,gates,first,dur,tick,kind,pars):
    out=np.empty((len(pars),12))
    for k in prange(len(pars)):out[k]=replay(op,hi,cl,ma,vm,atr,zs,rs,gates,first,dur,tick,kind,pars[k])[0]
    return out

def metrics(curve,trades):
    eq=curve.equity.to_numpy();delta=np.diff(np.r_[CAP,eq]);weeks=len(eq);years=weeks/52.;peak=np.maximum.accumulate(np.r_[CAP,eq])[1:]
    pnl=trades.net_pnl.to_numpy() if len(trades) else np.array([])
    sh=float(delta.mean()/delta.std(ddof=1)*np.sqrt(52)) if delta.std(ddof=1)>1e-9 else np.nan
    net=float(eq[-1]-CAP);dd=float((peak-eq).max());entries=float(curve.entries.sum())
    return dict(start=str(curve.index[0].date()),end=str(curve.index[-1].date()),years=years,net_profit=net,sharpe=sh,entries_per_year=entries/years,closed_per_year=float(curve.closed.sum()/years),entries=entries,closed=float(curve.closed.sum()),meets_two=entries/years>=2,max_dd_usd=dd,dd_allocation_pct=dd/BUDGET*100,annual_return_allocation_pct=net/BUDGET/years*100,avg_exposure_pct=float(curve.exposure.mean()/BUDGET*100),peak_exposure_pct=float(curve.exposure.max()/BUDGET*100),profit_factor=float(pnl[pnl>0].sum()/-pnl[pnl<0].sum()) if (pnl<0).any() else np.nan,fees=float(curve.fees.sum()),min_cash=float(curve.cash.min()))

def combine(parts):
    curves=[x[1] for x in parts];assert all(c.index.equals(curves[0].index) for c in curves)
    n=len(parts);out=curves[0]*0
    for c in curves:
        for key in ['equity','cash']:out[key]+=(c[key]-CAP)/n
        for key in ['deployed','exposure','realized','fees']:out[key]+=c[key]/n
        for key in ['entries','closed']:out[key]+=c[key]
    out[['equity','cash']]+=CAP
    ts=[]
    for j,(_,_,t) in enumerate(parts):
        t=t.copy();t['sleeve']=j+1
        for key in ['quantity','entry_cost','net_pnl']:t[key]/=n
        ts.append(t)
    tr=pd.concat(ts,ignore_index=True)
    assert out.cash.min()>=0 and out.deployed.max()<=BUDGET+1e-6
    return metrics(out,tr),out,tr
