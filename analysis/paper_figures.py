import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
C=['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.edgecolor':'#c2c2c2','axes.labelcolor':'#191919',
 'xtick.color':'#666666','ytick.color':'#666666','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
 'grid.color':'#e7e7e7','grid.linewidth':0.8,'axes.axisbelow':True,'legend.frameon':False})
NM={'BOOTSTRAP':'Bootstrap','TABDDPM':'TabDDPM','ARF':'ARF','RTVAE':'RTVAE','TVAE':'TVAE','BAYES_NET':'Bayesian network','CTGAN':'CTGAN','COPULA_GAN':'CopulaGAN','NFLOW':'Normalizing flow','TABFAIRGAN':'TabFairGAN','GAUSSIAN_COPULA':'Gaussian copula','TABFAIRGAN_FAIR':'TabFairGAN fair','REAL_BASELINE':'Real data'}
DN={'trung_performance':'Performance','trung_dropout':'Dropout','trung_oulad':'OULAD','law_school':'Law School','adult':'Adult','compas':'COMPAS'}
# Fig 2 cohort size
s=pd.read_csv('results/size/report/size.csv'); S=[250,500,1000,2000,3500]
fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
d=s[s.base_dataset=='trung_dropout']
r=d[d.method=='REAL_BASELINE'].set_index('train_size').RF_bal_acc_mean.reindex(S)
ax[0].plot(S,r,color='#888888',ls='--',lw=1.5,label='Real data')
for i,(m,mk) in enumerate([('ARF','o'),('BAYES_NET','s'),('TABDDPM','^'),('TVAE','D'),('CTGAN','v')]):
    y=d[d.method==m].set_index('train_size').RF_bal_acc_mean.reindex(S)
    ax[0].plot(S,y,color=C[i],lw=2,marker=mk,ms=5,mec='white',mew=1,label=NM[m])
ax[0].set_xscale('log'); ax[0].set_xticks(S); ax[0].set_xticklabels([f'{x:,}' for x in S]); ax[0].minorticks_off()
ax[0].set_xlabel('Training rows'); ax[0].set_ylabel('Balanced accuracy'); ax[0].set_ylim(0.4,0.9)
ax[0].set_title('(a) Utility on Dropout',loc='left',fontsize=9)
ax[0].legend(loc='lower right',fontsize=7.5)
d=s[s.base_dataset=='trung_oulad']
for i,(m,mk) in enumerate([('ARF','o'),('BAYES_NET','s'),('TABDDPM','^'),('TVAE','D'),('TABFAIRGAN','v'),('TABFAIRGAN_FAIR','P')]):
    y=d[d.method==m].set_index('train_size').gf_groups_lost_mean.reindex(S)
    col=C[i] if i<5 else C[6]
    ax[1].plot(S,y,color=col,lw=2,marker=mk,ms=5,mec='white',mew=1,label=NM[m])
ax[1].set_xscale('log'); ax[1].set_xticks(S); ax[1].set_xticklabels([f'{x:,}' for x in S]); ax[1].minorticks_off()
ax[1].set_xlabel('Training rows'); ax[1].set_ylabel('Groups lost (of 20)'); ax[1].set_ylim(-0.5,13)
ax[1].set_title('(b) Group loss on OULAD',loc='left',fontsize=9)
ax[1].legend(loc='upper right',fontsize=7.5)
fig.tight_layout(); fig.savefig('paper/fig/fig_size.pdf'); fig.savefig('paper/fig/fig_size.png',dpi=150)
# Fig 3 erasure vs gap ratio
r3=pd.read_csv('results/main/report/rq3_erasure.csv'); r3=r3[~r3.method.isin(['REAL_BASELINE','BOOTSTRAP'])].dropna(subset=['gf_erasure_ratio_mean','tpr_gap_ratio_mean'])
fam={'GAUSSIAN_COPULA':0,'BAYES_NET':0,'ARF':0,'TABDDPM':1,'CTGAN':1,'COPULA_GAN':1,'TVAE':1,'RTVAE':1,'NFLOW':1,'TABFAIRGAN':2,'TABFAIRGAN_FAIR':2}
lab=['Statistical and tree (Gaussian copula, Bayesian network, ARF)','Deep (CTGAN, CopulaGAN, TVAE, RTVAE, flow, TabDDPM)','Fairness-aware (TabFairGAN, TabFairGAN fair)']
mk=['o','^','s']
fig,ax=plt.subplots(figsize=(6.4,4.0))
ax.axhline(1,color='#c2c2c2',lw=1,ls='--'); ax.axvline(1,color='#c2c2c2',lw=1,ls='--')
for f in range(3):
    x=r3[r3.method.map(fam)==f]
    ax.scatter(x.gf_erasure_ratio_mean,x.tpr_gap_ratio_mean,s=34,color=C[f],marker=mk[f],edgecolor='white',linewidth=1,label=lab[f],zorder=3)
ax.set_xscale('symlog',linthresh=0.1); ax.set_xticks([0,0.1,0.25,0.5,1,2,4]); ax.set_xticklabels(['0','0.1','0.25','0.5','1','2','4']); ax.minorticks_off()
ax.set_xlabel('Erasure ratio in the synthetic data (synthetic / real outcome-rate spread)')
ax.set_ylabel('Classifier TPR gap / real-data gap')
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.17),ncol=1,fontsize=7.5)
fig.tight_layout(); fig.savefig('paper/fig/fig_erasure.pdf'); fig.savefig('paper/fig/fig_erasure.png',dpi=150)
# Fig 4 LLM erasure
L=pd.read_csv('results/llm/report/per_run.csv'); L=L[L.method.str.startswith('LLM')]
t=L.groupby(['dataset','method']).gf_erasure_ratio.mean().unstack()
ds=['trung_performance','trung_dropout','trung_oulad','law_school','compas']; ms=['LLM_NOSEM','LLM_EXT','LLM_EXT_FAIR','LLM_EPIC']
ml={'LLM_NOSEM':'No meanings (NOSEM)','LLM_EXT':'Meanings + random rows (EXT)','LLM_EXT_FAIR':'EXT + fairness instruction','LLM_EPIC':'Group-balanced rows (EPIC)'}
fig,ax=plt.subplots(figsize=(7.2,2.8)); w=0.19; xs=np.arange(len(ds))
for i,m in enumerate(ms):
    ax.bar(xs+(i-1.5)*(w+0.01),t.loc[ds,m],width=w,color=C[i],label=ml[m],edgecolor='white',linewidth=0)
ax.axhline(1,color='#191919',lw=1,ls='--'); ax.text(4.42,1.06,'real\nspread',fontsize=7.5,color='#666666',ha='left',va='bottom'); ax.set_xlim(-0.55,4.85)
ax.set_xticks(xs); ax.set_xticklabels([DN[d] for d in ds]); ax.set_ylabel('Erasure ratio'); ax.grid(axis='x',visible=False)
ax.legend(ncol=2,fontsize=7.5,loc='upper left',bbox_to_anchor=(0.0,1.0))
ax.set_ylim(0,4.6)
fig.tight_layout(); fig.savefig('paper/fig/fig_llm.pdf'); fig.savefig('paper/fig/fig_llm.png',dpi=150)
print('ok')
