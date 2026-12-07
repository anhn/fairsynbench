import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LogNorm
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.edgecolor':'#c2c2c2','xtick.color':'#666666','ytick.color':'#666666',
 'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
NM={'BOOTSTRAP':'Bootstrap','TABDDPM':'TabDDPM','ARF':'ARF','RTVAE':'RTVAE','TVAE':'TVAE','BAYES_NET':'Bayesian network','CTGAN':'CTGAN','COPULA_GAN':'CopulaGAN','NFLOW':'Normalizing flow','TABFAIRGAN':'TabFairGAN','GAUSSIAN_COPULA':'Gaussian copula','TABFAIRGAN_FAIR':'TabFairGAN fair','LLM_NOSEM':'LLM NOSEM','LLM_EXT':'LLM EXT','LLM_EXT_FAIR':'LLM EXT_FAIR','LLM_EPIC':'LLM EPIC','DECAF':'DECAF'}
DS=['trung_performance','trung_dropout','trung_oulad','law_school','adult','compas']
DN=['Performance','Dropout','OULAD','Law School','Adult','COMPAS']
pr=pd.read_csv('results/main/report/per_run.csv')
# CD diagram
syn=[m for m in NM if m in set(pr.method) and m!='REAL_BASELINE']
b=pr[pr.method.isin(syn)].groupby(['method','dataset']).RF_bal_acc.mean().unstack()[DS]
rk=b.rank(ascending=False).mean(axis=1).sort_values()
cd=6.80
fig,ax=plt.subplots(figsize=(7.2,2.3))
ax.set_xlim(0.5,12.5); ax.set_ylim(0,1); ax.invert_xaxis()
ax.axis('off')
ax.hlines(0.8,1,12,color='#191919',lw=1)
for t in range(1,13): ax.vlines(t,0.78,0.82,color='#191919',lw=1); ax.text(t,0.86,str(t),ha='center',fontsize=7.5)
items=list(rk.items())
left=items[:6]; right=items[6:]
for i,(m,r) in enumerate(left):
    y=0.66-i*0.1; ax.plot([r,r,0.7],[0.8,y,y],color='#257de0',lw=1); ax.text(0.62,y,f'{NM[m]} ({r:.1f})',va='center',ha='right',fontsize=7.5) if False else ax.text(0.6,y,f'{NM[m]} ({r:.1f})',va='center',ha='left',fontsize=7.5)
for i,(m,r) in enumerate(right):
    y=0.66-i*0.1; ax.plot([r,r,12.3],[0.8,y,y],color='#f47230',lw=1); ax.text(12.4,y,f'({r:.1f}) {NM[m]}',va='center',ha='right',fontsize=7.5)
ax.hlines(0.95,1,1+cd,color='#191919',lw=2); ax.text(1+cd/2,0.985,'CD = 6.8',ha='center',fontsize=7.5)
fig.tight_layout(); fig.savefig('paper/fig/fig_cd.pdf'); fig.savefig('paper/fig/fig_cd.png',dpi=150)
# trade-off: per method, mean balanced accuracy vs mean gap ratio (valid), size=uninformative
real=pr[pr.method=='REAL_BASELINE'].groupby('dataset').RF_tpr_gap.mean()
d=pr[pr.method.isin(syn)].copy()
d['ratio']=d.RF_tpr_gap_valid/d.dataset.map(real)
d['unin']=d.degenerate.astype(bool)|d.RF_bal_acc.isna()
g=d.groupby('method').agg(ba=('RF_bal_acc','mean'),gr=('ratio','mean'),un=('unin','mean'))
fig,ax=plt.subplots(figsize=(6.2,3.6))
ax.grid(True,color='#e7e7e7'); ax.set_axisbelow(True)
ax.axvline(1,color='#c2c2c2',ls='--',lw=1)
sc=ax.scatter(g.gr,g.ba,s=30+300*g.un,color='#257de0',alpha=0.85,edgecolor='white',lw=1,zorder=3)
off={'TABDDPM':(-6,2),'BOOTSTRAP':(6,4),'ARF':(6,-3),'TVAE':(6,2),'BAYES_NET':(6,-3),'GAUSSIAN_COPULA':(6,0),'TABFAIRGAN_FAIR':(6,-6),'CTGAN':(6,-9),'COPULA_GAN':(6,4),'NFLOW':(6,-6),'TABFAIRGAN':(6,4),'RTVAE':(6,2)}
for m,r in g.iterrows(): ax.annotate(NM[m],(r.gr,r.ba),xytext=off.get(m,(5,0)),textcoords='offset points',fontsize=7.5,color='#191919',va='center',ha='right' if off.get(m,(5,0))[0]<0 else 'left')
ax.axhline(pr[pr.method=='REAL_BASELINE'].RF_bal_acc.mean(),color='#888888',ls=':',lw=1); ax.text(0.42,0.712,'real data',fontsize=7.5,color='#666666')
ax.set_xlabel('Valid TPR gap relative to real data (mean over datasets; <1 looks fairer)')
ax.set_ylabel('Balanced accuracy (mean over 6 datasets)')
for s,l in [(0,'0%'),(0.3,'30%'),(0.6,'60%')]: ax.scatter([],[],s=30+300*s,color='#257de0',alpha=0.85,label=l)
ax.legend(title='Uninformative runs',fontsize=7,title_fontsize=7,loc='lower right',labelspacing=1.2)
fig.tight_layout(); fig.savefig('paper/fig/fig_tradeoff.pdf'); fig.savefig('paper/fig/fig_tradeoff.png',dpi=150)
# erasure heatmap
L=pd.read_csv('results/llm/report/per_run.csv'); L=L[L.method.str.startswith('LLM')]
D=pd.read_csv('results/decaf/report/per_run.csv'); D=D[D.method=='DECAF']
allr=pd.concat([pr,L,D])
order=['BOOTSTRAP','TABDDPM','ARF','RTVAE','BAYES_NET','GAUSSIAN_COPULA','NFLOW','TVAE','CTGAN','COPULA_GAN','TABFAIRGAN','TABFAIRGAN_FAIR','DECAF','LLM_NOSEM','LLM_EXT','LLM_EXT_FAIR','LLM_EPIC']
E=allr.groupby(['method','dataset']).gf_erasure_ratio.mean().unstack().reindex(order)[DS]
V=np.log2(E.clip(lower=1/16).values.astype(float))
fig,ax=plt.subplots(figsize=(6.2,5.0))
im=ax.imshow(V,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-4,vcenter=0,vmax=2),aspect='auto')
for i in range(V.shape[0]):
    for j in range(V.shape[1]):
        v=E.values[i,j]
        ax.text(j,i,'–' if pd.isna(v) else f'{v:.2f}',ha='center',va='center',fontsize=7,color='white' if (not pd.isna(v) and (v<0.2 or v>2.6)) else '#191919')
ax.set_xticks(range(6)); ax.set_xticklabels(DN); ax.set_yticks(range(len(order))); ax.set_yticklabels([NM[m] for m in order])
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
for y in [0.5,11.5,12.5]: ax.axhline(y,color='white',lw=2)
cb=fig.colorbar(im,ax=ax,fraction=0.04,pad=0.02,ticks=[-4,-2,-1,0,1,2]); cb.ax.set_yticklabels(['1/16','1/4','1/2','1','2','4']); cb.set_label('Erasure ratio (log scale)\nblue = flattened, red = amplified',fontsize=7.5); cb.outline.set_visible(False)
fig.tight_layout(); fig.savefig('paper/fig/fig_heatmap.pdf'); fig.savefig('paper/fig/fig_heatmap.png',dpi=150)
print(g.round(3)); print(rk.round(2))
