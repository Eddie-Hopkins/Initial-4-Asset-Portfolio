"""Replay only the agreed frozen 1985-2026 histories; no optimizer or network access."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
START='1985-02-01';END='2026-11-13';CAP=1000000.

def replay_all():
    from .engines.fixed import Data
    from .engines.msa import MSA
    from .engines.donchian import dc_replay
    from .engines import core,cross,er
    settings=json.loads((ROOT/'config/settings.json').read_text())['assets']
    selected=json.loads((ROOT/'config/selection.json').read_text())['families']
    output=ROOT/'results/replay';output.mkdir(parents=True,exist_ok=True)
    checks=[]
    for asset,families in selected.items():
        data=Data(asset);msa=MSA(data)
        for family in families:
            spec=settings[asset][family];params=spec['params']
            if family=='DC':
                frame=data.d[['open','high','low','close']].copy();frame.attrs['asset']=asset
                curve,trades,entries,fees=dc_replay(frame,params,spec['mode'],START,END)
            elif family=='Cross':
                raw=data.d;op=data.op;cl=data.cl
                ma=core.ma_matrix(raw.close,250,spec['ma_type'],raw.index.to_series().diff().dt.days.gt(8).to_numpy(),mask_ema=True)
                empty=np.empty((len(raw),1));p=np.asarray(params,dtype=np.int64)
                abc,en,ex=core.signals(cl,op,ma,empty,empty,empty,p,2)
                first=int(raw.index.searchsorted(START));dur=np.r_[np.diff(raw.index.values).astype('timedelta64[D]').astype(int)//7,1].astype(float)
                met,h,t=cross.replay(op,cl,abc,np.ones(len(raw),bool),en,ex,2,dur[first:].sum()/52,first,.001,data.tick,100000.,True,52.,dur)
                dates=raw.index[first:];curve=pd.DataFrame(h[first:],index=dates,columns=['equity','cash','deployed','exposure']).reindex(pd.date_range(START,END,freq='W-FRI')).ffill()
                trades=pd.DataFrame(t,columns=['entry_i','exit_i','slot','entry_cost','net_pnl','quantity','exit_at_close'])
                for k in ['entry','exit']:trades[k+'_date']=[str(raw.index[int(i)].date()) for i in trades[k+'_i']]
            elif family=='ER':
                ed=er.Data(asset)
                pars=[[p['direction_weeks'],p['er_weeks'],round(p['entry_threshold']*20),round((p['entry_threshold']-p['exit_threshold'])*20)] for p in params]
                _,curve,trades=er.detail_replay(ed,pars,'Full')
                trades=trades.rename(columns={'entry_label':'entry_date','exit_label':'exit_date'})
            else:
                curves=[];logs=[]
                for i,p in enumerate(params):
                    if family=='MSA':
                        args=data.args(0,'SMA',START,END);dates=data.d.index[args[9]:len(args[0])]
                        msa.periods['review']=(args,dates,pd.date_range(START,END,freq='W-FRI'))
                        _,q,t=msa.detail(p,'review')
                    elif family=='Price':
                        _,q,t=data.detail([p['length'],p['ATR_length'],round(p['ATR_multiplier']*4),0],0,p['type'],START,END)
                    else:
                        _,q,t=data.detail(p,3 if family=='Volume' else 4,'SMA',START,END)
                    curves.append(q[['equity','cash','deployed','exposure']]);t=t.copy()
                    for k in ['quantity','entry_cost','net_pnl']:t[k]/=len(params)
                    t['component']=f'sleeve{i+1}';logs.append(t)
                curve=sum(curves)/len(curves);trades=pd.concat(logs,ignore_index=True)
            curve=curve[['equity','cash','deployed','exposure']].copy()
            curve[['equity','cash']]-=900000.
            flows=trades.groupby('exit_date').net_pnl.sum() if len(trades) else pd.Series(dtype=float)
            curve['realized']=pd.Series([flows.get(str(dt.date()),0.) for dt in curve.index],index=curve.index).cumsum()
            expected=pd.read_csv(ROOT/f'data/histories/{asset}_{family}.csv.gz',index_col=0,parse_dates=True)
            assert curve.index.equals(expected.index)
            for k in ['equity','cash','deployed','exposure','realized']:
                np.testing.assert_allclose(curve[k],expected[k],atol=2e-5,rtol=1e-10,err_msg=f'{asset}/{family}/{k}')
            saved_trades=pd.read_csv(ROOT/f'data/trades/{asset}_{family}.csv.gz')
            assert len(trades)==len(saved_trades)
            np.testing.assert_allclose(trades.net_pnl.sum(),saved_trades.net_pnl.sum(),atol=1e-5)
            curve.to_csv(output/f'{asset}_{family}.csv.gz',index_label='date')
            trades.to_csv(output/f'{asset}_{family}_trades.csv.gz',index=False)
            checks.append(dict(asset=asset,family=family,weeks=len(curve),closed_trades=len(trades),max_equity_error=float(abs(curve.equity-expected.equity).max()),passed=True))
            print('Reconciled',asset,family,flush=True)
    result=pd.DataFrame(checks);result.to_csv(ROOT/'results/replay_validation.csv',index=False)
    return result

if __name__=='__main__':
    print(replay_all().to_string(index=False))
