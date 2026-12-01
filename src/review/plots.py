"""Saved-result visualizations; plotting does not refit or change strategy settings."""
import json,math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .analysis import ROOT,SELECTION,ASSETS,label,rolling_data

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'figure.dpi':110})
COLORS=['#146482','#ce772d','#7b5599']
FIGURES=ROOT/'results/figures';FIGURES.mkdir(parents=True,exist_ok=True)

def rolling_plot(key=('Portfolio','Combined'),window=156):
    d=rolling_data(key,window);fig,ax=plt.subplots(4,1,figsize=(12,12),sharex=True,layout='constrained')
    ax[0].plot(d.index,d.strategy_pnl_sharpe,label='Strategy: fixed-dollar P&L',color=COLORS[0])
    ax[0].plot(d.index,d.strategy_nav_sharpe,label='Strategy: account % return',color=COLORS[2],alpha=.8)
    ax[0].plot(d.index,d.buyhold_price_sharpe,label='Buy-and-hold: account % return',color=COLORS[1],alpha=.8)
    ax[0].axhline(0,color='grey',lw=.7);ax[0].set_ylabel(f'{window}-week Sharpe');ax[0].legend(fontsize=8,ncol=3)
    ax[1].fill_between(d.index,d.mtm_dd_initial_pct,0,color=COLORS[0],alpha=.2)
    ax[1].plot(d.index,d.mtm_dd_initial_pct,label='Mark-to-market',color=COLORS[0])
    ax[1].plot(d.index,d.realized_dd_initial_pct,label='Closed trades',color=COLORS[2])
    ax[1].set_ylabel('Underwater / initial capital (%)');ax[1].legend(fontsize=8)
    ax[2].plot(d.index,d.mtm_dd_peak_pct,label='Strategy',color=COLORS[0])
    ax[2].plot(d.index,d.buyhold_dd_peak_pct,label='Buy-and-hold',color=COLORS[1])
    ax[2].set_ylabel('Underwater / account peak (%)');ax[2].legend(fontsize=8)
    ax[3].plot(d.index,d.trailing_mdd_initial_pct,color=COLORS[0]);ax[3].set_ylabel(f'{window}-week max DD / initial (%)')
    for a in ax:a.axvline(pd.Timestamp('2015-01-01'),color='black',ls='--',lw=.8)
    fig.suptitle(label(key)+' | continuous frozen history',fontsize=15)
    ax[-1].set_xlabel('IS/later boundary: January 2015. Trailing windows can span the boundary; no future observations.')
    fig.text(.01,-.02,'No dividends. Strategy includes existing costs; benchmark excludes costs. First Sharpe conventions differ. Exposure is not matched.\nUnderwater curves use since-inception peaks; trailing MDD recomputes peaks inside the trailing window. Initial capital $100,000 per standalone series.',fontsize=8)
    name='_'.join(key);fig.savefig(FIGURES/f'rolling_{name}.png',bbox_inches='tight');d.to_csv(ROOT/f'results/rolling_{name}.csv',index_label='date')
    return fig

PARAMETER_NAMES={
 'MSA':['Reference MA type','Reference length','Momentum MA type','Momentum length','ATR length','ATR multiplier (quarters)'],
 'TCVD':['Fast price MA','Slow price MA','Short volatility MA','Long volatility MA','Regression length'],
 'Price':['Price MA length','ATR length','ATR multiplier (quarters)','Lag'],
 'Volume':['Volume lookback','RSI length','RSI threshold','Entry Z (quarters)','Exit Z (quarters)'],
 'Cross':['Fast MA','Middle MA','Slow MA','Ratio gate'],
 'DC':['Channel 1','Channel 2','Channel 3','Channel 4'],
 'ER':['Direction weeks','ER weeks','Entry threshold (twentieths)','Exit buffer (twentieths)']}

def sensitivity(spec):
    df=pd.read_csv(ROOT/spec['file']);cols=spec['parameter_columns'];family=spec['family'];params=spec['canonical_parameters']
    assert all(k in df for k in cols)
    vary={'MSA':[1,3,4,5],'Price':[0,1,2],'Cross':[0,1,2],'ER':[0,1,2]}.get(family,list(range(len(cols))))
    fig,axes=plt.subplots(len(params),len(vary),figsize=(3.4*len(vary),2.8*len(params)+1.5),squeeze=False,layout='constrained')
    report=[];points=[]
    for sleeve,par in enumerate(params):
        center=df[np.logical_and.reduce([df[k].eq(v).to_numpy() for k,v in zip(cols,par)])]
        report.append(dict(asset=spec['asset'],family=family,sleeve=sleeve+1,canonical_in_saved_grid=bool(len(center)),canonical_sharpe=float(center.sharpe.iloc[0]) if len(center) else np.nan))
        for panel,j in enumerate(vary):
            mask=np.ones(len(df),bool)
            for k,(col,value) in enumerate(zip(cols,par)):
                if k!=j:mask &= df[col].eq(value).to_numpy()
            # Only exact one-coordinate perturbations already saved; no interpolation/refitting.
            radius=1 if (family=='ER' and j==2) or (family=='MSA' and j==5) or (family=='Price' and j==2) or (family=='Volume' and j>=3) else 2
            mask &= df[cols[j]].sub(par[j]).abs().le(radius).to_numpy()
            z=df[mask].sort_values(cols[j]);a=axes[sleeve,panel]
            if len(z):
                a.scatter(z[cols[j]],z.sharpe,color=COLORS[0],s=32)
                if len(center):a.scatter([par[j]],[center.sharpe.iloc[0]],color=COLORS[1],marker='*',s=150,zorder=5)
                for _,r in z.iterrows():
                    dd=r.get('max_dd_usd',r.get('dd_usd',np.nan))/1000
                    if pd.isna(dd):dd=r.get('dd_pct',r.get('dd',np.nan))
                    points.append(dict(asset=spec['asset'],family=family,sleeve=sleeve+1,axis=PARAMETER_NAMES[family][j],parameter_value=r[cols[j]],canonical_value=par[j],is_canonical=bool(r[cols[j]]==par[j]),sharpe=r.sharpe,dd_initial_pct=dd))
            else:a.text(.5,.5,'No saved axial points',ha='center',va='center',transform=a.transAxes)
            a.axvline(par[j],color=COLORS[1],alpha=.4,lw=.8);a.set_xlabel(PARAMETER_NAMES[family][j]);a.set_ylabel(f'{"Portfolio" if family in ["DC","Cross"] else "Sleeve "+str(sleeve+1)} IS Sharpe')
            a.set_title(f'Canonical: {par[j]} | saved points: {len(z)}',fontsize=9)
            if not len(center):a.text(.05,.95,'Canonical absent from this saved grid',va='top',transform=a.transAxes,fontsize=7,color='darkred')
    fig.suptitle(f"{spec['asset']} / {family}: saved local parameter sensitivity\nOriginal IS: {spec['training_start']} to {spec['training_end']} | orange star = canonical",fontsize=13)
    fig.text(.01,-.10,'One parameter varies; others fixed to the canonical sleeve settings. Points are saved observations only; missing settings are not estimated.\nMSA/Price/TCVD/Volume/ER plots are individual sleeves, not the combined family or portfolio. DC/Cross evaluate their joint strategy settings.\nCategorical choices and ER exit buffer stay fixed. Original fitting dates differ from the common 1985-onward reporting period.',fontsize=8)
    fig.savefig(FIGURES/f"psa_{spec['asset']}_{family}.png",bbox_inches='tight')
    return fig,pd.DataFrame(report),pd.DataFrame(points)

def build_all():
    with PdfPages(ROOT/'reports/rolling_sharpe_and_drawdowns.pdf') as pdf:
        for key in [('Portfolio','Combined')]+[(a,'Combined') for a in ASSETS]+[(a,m) for a,ms in SELECTION.items() for m in ms]:
            fig=rolling_plot(key);pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    status=[];points=[]
    with PdfPages(ROOT/'reports/parameter_sensitivity.pdf') as pdf:
        for spec in json.loads((ROOT/'config/psa_sources.json').read_text()):
            fig,s,p=sensitivity(spec);status.append(s);points.append(p);pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    status=pd.concat(status,ignore_index=True);points=pd.concat(points,ignore_index=True)
    status.to_csv(ROOT/'results/psa_coverage.csv',index=False);points.to_csv(ROOT/'results/psa_local_points.csv',index=False)
    return status

if __name__=='__main__':print(build_all().to_string(index=False))
