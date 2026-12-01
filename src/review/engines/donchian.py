import numpy as np
import pandas as pd
import math
CAP=1e6;BUDGET=1e5;FEE=.001
META={a:(.001 if a=="XAUUSD" else .01,1,1) for a in ["SPX","XAUUSD","NDX","XOM"]}
def round_tick(price,tick):
    return math.floor(price/tick+.5+1e-9)*tick

def fill_tick(price,tick):
    # Execution rounding is applied after slippage, unlike Pine's stop rounding.
    return math.floor(price/tick+.5)*tick
def dc_replay(frame,lengths,mode,start,end,benchmark=False,target=BUDGET):
    f=frame.loc[:end];first=int(f.index.searchsorted(start));n=len(f);slots=1 if benchmark else len(lengths)
    op,hi,lo,cl=f[['open','high','low','close']].to_numpy().T
    upper=[f.close.rolling(k).max().to_numpy() for k in lengths]
    lower=[f.close.rolling(k).min().to_numpy() for k in lengths]
    ma=f.close.rolling(52).mean().to_numpy()
    tick=META[frame.attrs['asset']][0]
    q=np.zeros(slots);cost=q.copy();ef=q.copy();ep=q.copy();at=np.zeros(slots,int);stop=np.full(slots,np.nan)
    pending=np.zeros(slots,bool);exitp=pending.copy();cash=CAP;fees=0.;entries=0;trades=[];hist=[]
    def sell(j,price,i,reason):
        nonlocal cash,fees
        value=q[j]*price;fee=value*FEE;cash+=value-fee;fees+=fee
        trades.append(dict(slot=j+1,entry_date=str(f.index[at[j]].date()),exit_date=str(f.index[i].date()),entry_price=ep[j],exit_price=price,quantity=q[j],entry_cost=cost[j],net_pnl=value-fee-cost[j]-ef[j],reason=reason))
        q[j]=cost[j]=ef[j]=0.;stop[j]=np.nan
    for i in range(first,n):
        for j in range(slots):
            if exitp[j] and q[j]>0:sell(j,fill_tick(op[i],tick)-tick,i,'close signal')
            exitp[j]=False
            if pending[j]:
                fill=fill_tick(op[i],tick)+tick;size=target/slots
                assert size*(1+FEE)<=cash+1e-8
                q[j]=size/fill;cost[j]=size;ef[j]=size*FEE;ep[j]=fill;at[j]=i
                cash-=size+ef[j];fees+=ef[j];entries+=1;pending[j]=False
            if not benchmark and mode=='resting' and q[j]>0 and np.isfinite(stop[j]) and round(fill_tick(lo[i],tick),9)<=round(stop[j],9):
                sell(j,fill_tick(min(op[i],stop[j]),tick)-tick,i,'resting stop')
        for j in range(slots):
            if benchmark:
                if q[j]>0:
                    if round(cl[i],9)<round(ma[i],9):exitp[j]=True
                elif i>=51 and round(cl[i],9)>round(ma[i],9) and i and round(cl[i-1],9)<=round(ma[i-1],9):pending[j]=True
            else:
                mid=(upper[j][i]+lower[j][i])/2
                if q[j]>0:
                    if mode=='close' and round(cl[i],9)<=round(stop[j],9):exitp[j]=True;stop[j]=np.nan
                    else:
                        stop[j]=mid if np.isnan(stop[j]) else max(stop[j],mid)
                        if mode=='resting':stop[j]=round_tick(stop[j],tick)
                elif i>=lengths[j]-1 and cl[i]>=upper[j][i]:
                    pending[j]=True;stop[j]=round_tick(mid,tick) if mode=='resting' else mid
        hist.append(dict(date=f.index[i],equity=cash+q.sum()*cl[i],cash=cash,deployed=cost.sum(),exposure=q.sum()*cl[i]))
    curve=pd.DataFrame(hist).set_index('date');curve=curve.reindex(pd.date_range(curve.index[0],curve.index[-1],freq='W-FRI')).ffill()
    tr=pd.DataFrame(trades,columns=['slot','entry_date','exit_date','entry_price','exit_price','quantity','entry_cost','net_pnl','reason'])
    # Every actual entry gets exactly its equal share of the fixed budget.
    if len(tr):np.testing.assert_allclose(tr.entry_cost,target/slots,atol=1e-8)
    assert abs(curve.equity.iloc[-1]-(CAP+tr.net_pnl.sum()+np.sum(q*cl[-1]-cost-ef)))<1e-6
    return curve,tr,entries,fees
