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
VSTART=dict(SPX='1953-05-15',XAUUSD='2009-07-31',NDX='2002-02-15',XOM='1965-05-14')
for sub in ['inputs','curves','trades']:(OUT/sub).mkdir(parents=True,exist_ok=True)
P={'training_end':'2014-12-31','later_start':'2015-01-01','sizing':{'ticks':{a:(.001 if a=='XAUUSD' else .01) for a in START}}}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
class Data:
    def __init__(self,asset,training_only=False):
        self.asset=asset;self.tick=P['sizing']['ticks'][asset]
        src=ROOT/'data/market'/f'{asset}.csv'
        raw=pd.read_csv(src,usecols=['time','open','high','low','close'])
        dt=pd.to_datetime(raw.time,unit='s',utc=True).dt.tz_localize(None)
        adjusted=dt+pd.to_timedelta(dt.dt.weekday.eq(6).astype(int),unit='D')
        raw.index=pd.DatetimeIndex(adjusted.dt.to_period('W-SUN').dt.start_time+pd.Timedelta(days=4),name='date')
        raw['actual_open']=dt.to_numpy()
        assert raw.index.is_unique and raw.index.is_monotonic_increasing
        raw_first=str(raw.index[0].date());raw_last=str(raw.index[-1].date())
        raw=raw.loc[:P['training_end'] if training_only else END].copy()
        first=int(raw.index.searchsorted(START[asset]));warm=first
        while warm>0 and first-warm<75 and (raw.index[warm]-raw.index[warm-1]).days<=8:warm-=1
        self.frame=raw.iloc[warm:].copy()
        self.first=first-warm
        self.dates=self.frame.index
        self.op=self.frame.open.to_numpy(float);self.cl=self.frame.close.to_numpy(float)
        assert np.isfinite(self.frame[['open','high','low','close']]).all().all()
        assert (self.op>self.tick).all() and (self.cl>0).all()
        self.er=efficiencies(self.cl)
        self.source=dict(asset=asset,path=str(src),sha256=sha(src),raw_first_label=raw_first,raw_last_label=raw_last,
          requested_start=START[asset],first_actual_bar_label=str(self.dates[self.first].date()),
          first_actual_open=str(self.frame.actual_open.iloc[self.first]),warmup_bars=self.first,
          warmup_first_label=str(self.dates[0].date()) if self.first else None,
          training_only=training_only,loaded_through=str(self.dates[-1].date()),
          missing_calendar_weeks=int(len(pd.date_range(self.dates[self.first],self.dates[-1],freq='W-FRI'))-len(self.dates[self.first:])))

    def window(self,period='IS'):
        st=P['later_start'] if period=='OOS' else START[self.asset]
        en=P['training_end'] if period=='IS' else END
        first=int(self.dates.searchsorted(st));n=int(self.dates.searchsorted(en,side='right'))
        dates=self.dates[first:n]
        calendar=pd.date_range(dates[0],dates[-1],freq='W-FRI',name='date')
        slots=((dates-calendar[0]).days//7).to_numpy(np.int64)
        return self.op[:n],self.cl[:n],self.er[:,:n],first,slots,len(calendar),self.tick,calendar

    def single_grid(self,pars,period='IS'):
        args=self.window(period)
        return batch(*args[:-1],np.asarray(pars,np.int64))

    def curves(self,pars,period='IS'):
        args=self.window(period)
        return streams(*args[:-1],np.asarray(pars,np.int64))

@njit(cache=True)
def efficiencies(cl):
    n=len(cl);out=np.full((76,n),np.nan)
    prefix=np.zeros(n)
    for i in range(1,n):prefix[i]=prefix[i-1]+abs(cl[i]-cl[i-1])
    for e in range(1,76):
        for i in range(e,n):
            noise=prefix[i]-prefix[i-e]
            out[e,i]=np.round(abs(cl[i]-cl[i-e])/noise,10) if noise>1e-12 else 0.
    return out

@njit(cache=True)
def active(i,cl,er,d,e,q):
    return i>=d and i>=e and cl[i]>cl[i-d] and er[e,i]>q/20.

@njit(cache=True)
def run_one(op,cl,er,first,slots,weeks,tick,p,detail=False):
    d,e,q,b=p;cash=CAP;units=0.;intent=False;ep=0.;peak=CAP;last=CAP
    dd=ss=fees=exposure_sum=0.;mincash=CAP;entries=closed=sw=ow=0
    curve=np.empty(weeks) if detail else np.empty(0)
    cashcurve=np.empty(weeks) if detail else np.empty(0)
    prevslot=-1
    for i in range(first,len(cl)):
        s=slots[i-first]
        if detail:
            for j in range(prevslot+1,s):curve[j]=last-CAP;cashcurve[j]=cash
        # No pre-window signal: initial intent is flat.
        if units>0 and not intent:
            val=units*(op[i]-tick);fee=val*FEE;cash+=val-fee;fees+=fee;units=0.;closed+=1
        elif units==0 and intent:
            ep=op[i]+tick;units=BUDGET/ep;cash-=BUDGET*(1+FEE);fees+=BUDGET*FEE;entries+=1
        exposure=units*cl[i];eq=cash+exposure
        delta=eq-last;ss+=delta*delta;peak=max(peak,eq);dd=max(dd,peak-eq);mincash=min(mincash,cash)
        duration=slots[i-first+1]-s if i+1<len(cl) else 1
        exposure_sum+=exposure*duration
        entry_signal=active(i,cl,er,d,e,q)
        intent=not (er[e,i]<(q-b)/20.) if units>0 else entry_signal
        if entry_signal:
            sw+=1
            if cl[i]<cl[i-e]:ow+=1
        if detail:curve[s]=eq-CAP;cashcurve[s]=cash
        last=eq;prevslot=s
    profit=last-CAP;mu=profit/weeks
    sd=np.sqrt(max(0.,(ss-weeks*mu*mu)/(weeks-1)))
    sharpe=mu/sd*np.sqrt(52.) if sd>1e-9 else np.nan
    metrics=np.array([profit,sharpe,dd/BUDGET*100,entries,closed,fees,mincash,exposure_sum/weeks/BUDGET*100,sw,ow])
    return metrics,curve,cashcurve

@njit(cache=True,parallel=True)
def batch(op,cl,er,first,slots,weeks,tick,pars):
    out=np.empty((len(pars),10))
    for j in prange(len(pars)):out[j]=run_one(op,cl,er,first,slots,weeks,tick,pars[j])[0]
    return out

@njit(cache=True,parallel=True)
def streams(op,cl,er,first,slots,weeks,tick,pars):
    metrics=np.empty((len(pars),10));curves=np.empty((len(pars),weeks));cash=np.empty_like(curves)
    for j in prange(len(pars)):metrics[j],curves[j],cash[j]=run_one(op,cl,er,first,slots,weeks,tick,pars[j],True)
    return metrics,curves,cash

def detail_replay(data,params,period='IS'):
    """Python accounting replay, also used for final cash and trade exports."""
    op,cl,er,first,slots,weeks,tick,calendar=data.window(period)
    k=len(params);size=BUDGET/k
    cash=CAP;units=np.zeros(k);intent=np.zeros(k,bool);entry=[None]*k
    hist=[];trades=[];held_count=down_count=direction_failed=0
    for i in range(first,len(cl)):
        ent=ext=0;real=fees=0.
        for j,p in enumerate(params):
            if units[j]>0 and not intent[j]:
                fill=op[i]-tick;value=units[j]*fill;fee=value*FEE
                cash+=value-fee;fees+=fee
                record=entry[j].copy();record.update(exit_label=str(data.dates[i].date()),exit_actual_open=str(data.frame.actual_open.iloc[i]),exit_price=fill,exit_fee=fee,net_pnl=value-fee-size*(1+FEE))
                trades.append(record);real+=record['net_pnl'];units[j]=0.;ext+=1
        for j,(d,e,q,b) in enumerate(params):
            if units[j]==0 and intent[j]:
                assert cash+1e-7>=size*(1+FEE), 'Unfunded entry'
                fill=op[i]+tick;units[j]=size/fill;cash-=size*(1+FEE);fees+=size*FEE;ent+=1
                entry[j]=dict(sleeve=j+1,d=int(d),e=int(e),threshold=q/20,buffer=b/20,exit_threshold=(q-b)/20,entry_label=str(data.dates[i].date()),entry_actual_open=str(data.frame.actual_open.iloc[i]),entry_price=fill,quantity=units[j],entry_cost=size,entry_fee=size*FEE,signal_label=str(data.dates[i-1].date()))
            intent[j]=bool(not (er[e,i]<(q-b)/20.)) if units[j]>0 else bool(i>=max(d,e) and cl[i]>cl[i-d] and er[e,i]>q/20.)
            if units[j]>0:
                held_count+=1
                down_count+=int(i>=e and cl[i]<cl[i-e])
                direction_failed+=int(i>=d and cl[i]<=cl[i-d])
        exposure=float(units.sum()*cl[i]);deployed=float(np.count_nonzero(units)*size)
        hist.append([cash+exposure,cash,exposure,deployed,ent,ext,real,fees])
    curve=pd.DataFrame(hist,index=data.dates[first:len(cl)],columns=['equity','cash','exposure','deployed','entries','closed','realized','fees'])
    flows=curve[['entries','closed','realized','fees']].reindex(calendar).fillna(0)
    curve=curve.reindex(calendar).ffill();curve[flows.columns]=flows
    tr=pd.DataFrame(trades)
    if tr.empty:tr=pd.DataFrame(columns=['sleeve','d','e','threshold','buffer','exit_threshold','entry_label','entry_actual_open','entry_price','quantity','entry_cost','entry_fee','signal_label','exit_label','exit_actual_open','exit_price','exit_fee','net_pnl'])
    if len(tr):
        tr['holding_weeks']=(pd.to_datetime(tr.exit_label)-pd.to_datetime(tr.entry_label)).dt.days/7
        quick_pct=float((tr.holding_weeks<=2).mean()*100);median_hold=float(tr.holding_weeks.median())
    else:quick_pct=median_hold=float('nan')
    eq=curve.equity.to_numpy();delta=np.diff(np.r_[CAP,eq]);peak=np.maximum.accumulate(np.r_[CAP,eq])[1:]
    realized=curve.realized.cumsum().to_numpy();rpeak=np.maximum.accumulate(np.r_[0.,realized])[1:]
    years=len(eq)/52.;net=eq[-1]-CAP;dd=float((peak-eq).max())
    stats=dict(start_label=str(calendar[0].date()),end_label=str(calendar[-1].date()),weeks=len(eq),years=years,net_profit=float(net),sharpe=float(delta.mean()/delta.std(ddof=1)*np.sqrt(52)) if delta.std(ddof=1)>1e-9 else float('nan'),dd_pct=dd/BUDGET*100,
      equity_peak_dd_pct=float(((peak-eq)/peak).max()*100),realized_dd_pct=float((rpeak-realized).max()/BUDGET*100),annual_return_pct=float(net/BUDGET/years*100),entries=int(curve.entries.sum()),closed=len(tr),entries_per_year=float(curve.entries.sum()/years),fees=float(curve.fees.sum()),avg_exposure_pct=float(curve.exposure.mean()/BUDGET*100),min_cash=float(curve.cash.min()),ending_open_sleeves=int(np.count_nonzero(units)),quick_exits_pct=quick_pct,median_hold_weeks=median_hold,er_down_held_pct=100*down_count/held_count if held_count else 0.,direction_failed_held_pct=100*direction_failed/held_count if held_count else 0.)
    np.testing.assert_allclose(curve.equity,curve.cash+curve.exposure,atol=1e-7)
    np.testing.assert_allclose(curve.equity,CAP+curve.realized.cumsum()+curve.exposure-curve.deployed*(1+FEE),atol=1e-6)
    assert curve.deployed.max()<=BUDGET+1e-7
    return stats,curve,tr
