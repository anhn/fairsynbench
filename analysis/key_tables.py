import pandas as pd, numpy as np
from scipy import stats
pd.set_option('display.width',250)
DS=['trung_performance','trung_dropout','trung_oulad','law_school','adult','compas']
DN={'trung_performance':'Perf','trung_dropout':'Dropout','trung_oulad':'OULAD','law_school':'Law','adult':'Adult','compas':'COMPAS'}
EDU=DS[:4]
M=['REAL_BASELINE','BOOTSTRAP','TABDDPM','ARF','RTVAE','TVAE','BAYES_NET','CTGAN','COPULA_GAN','NFLOW','TABFAIRGAN','GAUSSIAN_COPULA','TABFAIRGAN_FAIR']
pr=pd.read_csv('results/main/report/per_run.csv')
L=pd.read_csv('results/llm/report/per_run.csv'); L=L[L.method.str.startswith('LLM')]
D=pd.read_csv('results/decaf/report/per_run.csv'); D=D[D.method=='DECAF']
allr=pd.concat([pr,L,D])
def mat(col,df=allr,methods=None,fmt='{:.2f}',agg='mean'):
    t=df.groupby(['method','dataset'])[col].agg(agg).unstack()
    t=t.reindex(columns=DS)
    if methods: t=t.reindex(methods)
    return t
methods=M+['LLM_NOSEM','LLM_EXT','LLM_EXT_FAIR','LLM_EPIC','DECAF']
def md(t,fmt='{:.2f}',name='Method'):
    cols=[DN.get(c,c) for c in t.columns]
    s='| '+name+' | '+' | '.join(cols)+' |\n|'+'---|'*(len(cols)+1)+'\n'
    for i,r in t.iterrows():
        s+='| '+str(i)+' | '+' | '.join('–' if pd.isna(v) else fmt.format(v) for v in r)+' |\n'
    return s
out=[]
ba=mat('RF_bal_acc',methods=methods); ba['Edu mean']=ba[EDU].mean(axis=1); ba['All mean']=ba[DS].mean(axis=1)
out.append('## T_balacc\n'+md(ba))
tg=mat('RF_tpr_gap_valid',methods=methods); out.append('## T_tpr\n'+md(tg))
er=mat('gf_erasure_ratio',methods=methods); out.append('## T_erasure\n'+md(er))
gl=mat('gf_groups_lost',methods=methods); out.append('## T_lost\n'+md(gl,'{:.1f}'))
un=mat('degenerate',methods=methods); out.append('## T_uninf\n'+md(un*100,'{:.0f}%'))
# ranks by bal acc among synthetic generators (main 12 incl bootstrap) per dataset
syn=[m for m in M if m!='REAL_BASELINE']
b=mat('RF_bal_acc',df=pr,methods=syn)
rk=b.rank(ascending=False); rk['mean rank']=rk.mean(axis=1)
fr=stats.friedmanchisquare(*[b.loc[m].values for m in syn])
out.append('## T_rank\n'+md(rk.sort_values('mean rank'),'{:.1f}')+f'\nFriedman chi2={fr.statistic:.1f}, p={fr.pvalue:.2g}, k={len(syn)}, N={len(DS)}\n')
# CD Nemenyi
q=3.268 # q_0.05 for k=12 (Demsar table)
cd=q*np.sqrt(len(syn)*(len(syn)+1)/(6*len(DS))); out.append(f'Nemenyi CD(0.05)={cd:.2f}\n')
# per-seed Wilcoxon TabDDPM vs ARF bal acc, across datasets x seeds
a=pr[pr.method=='TABDDPM'].set_index(['dataset','seed']).RF_bal_acc; c=pr[pr.method=='ARF'].set_index(['dataset','seed']).RF_bal_acc
w=stats.wilcoxon(a.loc[c.index],c); out.append(f'TabDDPM vs ARF bal acc paired over 60 dataset-seeds: mean diff {(a.loc[c.index]-c).mean():.3f}, Wilcoxon p={w.pvalue:.2g}\n')
# RQ3 pooled: spearman over all dataset x method (synthetic main) erasure vs tpr_gap_ratio
r3=pd.read_csv('results/main/report/rq3_erasure.csv')
r3=r3[~r3.method.isin(['REAL_BASELINE','BOOTSTRAP'])]
rho=stats.spearmanr(r3.gf_erasure_ratio_mean,r3.tpr_gap_ratio_mean,nan_policy='omit')
out.append(f'RQ3 pooled (dataset x method, n={r3.dropna(subset=["gf_erasure_ratio_mean","tpr_gap_ratio_mean"]).shape[0]}): rho={rho.statistic:.2f} p={rho.pvalue:.2g}\n')
# privacy/fidelity macro
pv=pr.groupby('method')[['exact_match','dcr_ratio','tvd_mean','corr_diff','ks_mean']].mean().reindex(M)
out.append('## T_priv\n'+pv.round(3).to_markdown())
# time per method
tm=pr.groupby('method').total_seconds.agg(['sum','mean']).reindex(M); tm['sum']/=3600; tm['mean']/=60
out.append('## T_time\n'+tm.round(2).to_markdown())
open('results/key_tables.md','w').write('\n\n'.join(out))
