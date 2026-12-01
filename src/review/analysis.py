"""Transparent metrics for the frozen saved histories. No optimization or downloads."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
ASSETS=['SPX','XAUUSD','NDX','XOM']
NAMES=dict(SPX='S&P 500',XAUUSD='Gold',NDX='Nasdaq-100',XOM='Exxon Mobil')
FAMILIES=dict(DC='Donchian',Price='Price / MA',MSA='MSA',TCVD='TCVD',Cross='MA crossover',Volume='Volume + RSI',ER='ER A')
PERIODS={'IS':('1985-02-01','2014-12-31'),'OOS / later':('2015-01-01','2026-11-13'),'Full':('1985-02-01','2026-11-13')}
INITIAL=100000.;IX=pd.date_range('1985-02-01','2026-11-13',freq='W-FRI')
SELECTION=json.loads((ROOT/'config/selection.json').read_text())['families']

def load_histories():
    bank={}
    for asset,families in SELECTION.items():
        for family in families:
            q=pd.read_csv(ROOT/f'data/histories/{asset}_{family}.csv.gz',index_col=0,parse_dates=True)
            assert q.index.equals(IX)
            bank[asset,family]=q
        parts=[bank[asset,m] for m in families]
        bank[asset,'Combined']=blend(parts)
    bank['Portfolio','Combined']=blend([bank[a,'Combined'] for a in ASSETS])
    return bank

def blend(parts):
    # Dollar amounts are weighted; entry counts remain counts of sleeve entries.
    keys=['equity','cash','exposure','realized','fees','deployed']
    q=sum(x[keys] for x in parts)/len(parts)
    for k in ['entries','closed']:q[k]=sum(x[k] for x in parts)
    return q

def prices():
    return pd.DataFrame({a:pd.read_csv(ROOT/f'data/market/{a}.csv',index_col=0,parse_dates=True).close.reindex(IX).ffill() for a in ASSETS})

def label(key):
    a,m=key
    if a=='Portfolio':return 'Four assets - combined strategies'
    return NAMES[a]+(' - combined strategies' if m=='Combined' else ' / '+FAMILIES[m])

def sharpe(x):
    x=pd.Series(x).dropna();sd=x.std(ddof=1)
    return float(np.sqrt(52)*x.mean()/sd) if len(x)>1 and sd>1e-12 else np.nan

def metrics():
    rows=[];bank=load_histories();px=prices()
    for key,q in bank.items():
        pnl=q.equity.diff().fillna(q.equity.iloc[0]-INITIAL)
        nav=pnl/q.equity.shift(fill_value=INITIAL)
        for period,(start,end) in PERIODS.items():
            mask=(IX>=start)&(IX<=end);ids=np.flatnonzero(mask);i=ids[0]
            v=np.r_[INITIAL if i==0 else q.equity.iloc[i-1],q.equity[mask]]
            rv=np.r_[0 if i==0 else q.realized.iloc[i-1],q.realized[mask]]
            peak=np.maximum.accumulate(v);loss=peak-v;rloss=np.maximum.accumulate(rv)-rv
            rows.append(dict(label=label(key),asset=key[0],family=key[1],kind='strategy',period=period,sharpe=sharpe(pnl[mask]),sharpe_nav=sharpe(nav[mask]),net_profit=pnl[mask].sum(),net_initial_pct=100*pnl[mask].sum()/INITIAL,entries_per_year=q.entries[mask].sum()/(mask.sum()/52),mtm_dd_usd=loss.max(),mtm_dd_initial_pct=100*loss.max()/INITIAL,mtm_dd_peak_pct=100*(loss/peak).max(),realized_dd_usd=rloss.max(),realized_dd_initial_pct=100*rloss.max()/INITIAL,realized_dd_peak_pct=100*(rloss/(INITIAL+np.maximum.accumulate(rv))).max(),average_market_exposure=q.exposure[mask].mean(),average_entry_cost=q.deployed[mask].mean(),observations=mask.sum()))
    series={NAMES[a]+' - asset returns':px[a].pct_change(fill_method=None) for a in ASSETS}
    series['Four assets - equal weekly weights']=px.pct_change(fill_method=None).mean(axis=1)
    buyhold=(px/px.iloc[0]).mean(axis=1)*INITIAL
    series['Four assets - equal initial buy-and-hold']=buyhold.pct_change(fill_method=None)
    for name,r in series.items():
        value=INITIAL*(1+r.fillna(0)).cumprod()
        for period,(start,end) in PERIODS.items():
            mask=(IX>=start)&(IX<=end);i=np.flatnonzero(mask)[0]
            v=np.r_[INITIAL if i==0 else value.iloc[i-1],value[mask]];peak=np.maximum.accumulate(v)
            rows.append(dict(label=name,kind='asset price returns',period=period,sharpe=sharpe(r[mask]),sharpe_nav=sharpe(r[mask]),mtm_dd_peak_pct=100*((peak-v)/peak).max(),observations=r[mask].notna().sum()))
    return pd.DataFrame(rows)

def annual_returns():
    rows=[]
    for key,q in load_histories().items():
        pnl=q.equity.diff().fillna(q.equity.iloc[0]-INITIAL)
        for year in range(1985,2027):
            mask=IX.year==year;capital=q.deployed[mask].mean();profit=pnl[mask].sum()
            rows.append(dict(label=label(key),year=year,period='IS' if year<=2014 else 'OOS / later',partial=year in [1985,2026],return_pct=100*profit/capital if capital>1e-9 else np.nan,net_profit=profit,average_invested_entry_cost=capital))
    px=prices()
    for year in range(1985,2027):
        ids=np.flatnonzero(IX.year==year);start=ids[0];end=ids[-1];r=100*(px.iloc[end]/px.iloc[max(0,start-1)]-1)
        for a in ASSETS+['Portfolio']:
            rows.append(dict(label='Four assets - annual initial equal weights' if a=='Portfolio' else NAMES[a]+' - asset returns',year=year,period='IS' if year<=2014 else 'OOS / later',partial=year in [1985,2026],return_pct=r.mean() if a=='Portfolio' else r[a]))
    return pd.DataFrame(rows)

def annual_means(annual=None):
    annual=annual_returns() if annual is None else annual;rows=[]
    for name,g in annual.groupby('label',sort=False):
        for p in PERIODS:
            z=g if p=='Full' else g[g.period==p];z=z[~z.partial]
            rows.append(dict(label=name,period=p,arithmetic_mean_annual_return_pct=z.return_pct.mean(),complete_years=len(z),valid_years=z.return_pct.notna().sum()))
    return pd.DataFrame(rows)

def rolling_data(key=('Portfolio','Combined'),window=156):
    q=load_histories()[key];pnl=q.equity.diff().fillna(q.equity.iloc[0]-INITIAL)
    nav=pnl/q.equity.shift(fill_value=INITIAL)
    px=prices();benchmark=(px/px.iloc[0]).mean(axis=1)*INITIAL if key[0]=='Portfolio' else px[key[0]]/px[key[0]].iloc[0]*INITIAL
    br=benchmark.pct_change(fill_method=None)
    roll=lambda x:np.sqrt(52)*x.rolling(window,min_periods=window).mean()/x.rolling(window,min_periods=window).std(ddof=1).replace(0,np.nan)
    out=pd.DataFrame({'strategy_pnl_sharpe':roll(pnl),'strategy_nav_sharpe':roll(nav),'buyhold_price_sharpe':roll(br)},index=IX)
    qp=q.equity.cummax().clip(lower=INITIAL);rp=q.realized.cummax().clip(lower=0);bp=benchmark.cummax()
    out['mtm_dd_initial_pct']=100*(q.equity-qp)/INITIAL
    out['realized_dd_initial_pct']=100*(q.realized-rp)/INITIAL
    out['mtm_dd_peak_pct']=100*(q.equity-qp)/qp
    out['buyhold_dd_peak_pct']=100*(benchmark-bp)/bp
    # Rolling maximum drawdown recomputes peaks INSIDE each trailing window;
    # it is not a rolling max of the since-inception underwater series.
    vals=np.r_[INITIAL,q.equity.to_numpy()]
    trailing=np.full(len(q),np.nan)
    for i in range(window-1,len(q)):
        v=vals[i-window+1:i+2];peak=np.maximum.accumulate(v)
        trailing[i]=100*((peak-v)/INITIAL).max()
    out['trailing_mdd_initial_pct']=trailing
    return out

def verify_and_export():
    result=metrics();a=annual_returns();avg=annual_means(a)
    ref=pd.read_csv(ROOT/'data/reference/sharpe.csv')
    joined=ref.merge(result,on=['label','period'],suffixes=('_expected','_actual'),validate='one_to_one')
    assert len(joined)==len(ref)
    np.testing.assert_allclose(joined.sharpe_expected,joined.sharpe_actual,atol=1e-9)
    ref=pd.read_csv(ROOT/'data/reference/average_annual_returns.csv')
    joined=ref.merge(avg,on=['label','period'],suffixes=('_expected','_actual'),validate='one_to_one')
    assert len(joined)==len(ref)
    np.testing.assert_allclose(joined.arithmetic_mean_annual_return_pct_expected,joined.arithmetic_mean_annual_return_pct_actual,atol=1e-8,equal_nan=True)
    ref=pd.read_csv(ROOT/'data/reference/drawdown.csv')
    for key in load_histories():
        z=result[(result.asset==key[0])&(result.family==key[1])].set_index('period')
        old=ref[(ref.asset==key[0])&(ref.model==('Selected' if key[0]=='Portfolio' else key[1]))].set_index('period')
        np.testing.assert_allclose(z.loc[list(PERIODS),'mtm_dd_usd'],old.loc[list(PERIODS),'mtm_max_usd'],atol=1e-6)
        np.testing.assert_allclose(z.loc[list(PERIODS),'realized_dd_usd'],old.loc[list(PERIODS),'realized_max_usd'],atol=1e-6)
    dest=ROOT/'results';dest.mkdir(exist_ok=True)
    result.to_csv(dest/'performance.csv',index=False);a.to_csv(dest/'annual_returns.csv',index=False);avg.to_csv(dest/'annual_means.csv',index=False)
    (dest/'metric_validation.json').write_text(json.dumps({'passed':True,'sharpe_rows':len(pd.read_csv(ROOT/'data/reference/sharpe.csv')),'annual_average_rows':len(joined),'drawdown_series':len(load_histories())},indent=2))
    return result,a,avg

if __name__=='__main__':
    verify_and_export();print('Saved-reference metric reconciliation passed.')
