"""Reproduce aggregate table, LLM diagnostics and plots; no model training.
Run from anywhere: python analyze.py --data /path/Lebanese_Arabizi_to_Arabic.csv --predictions /path/to/three/raw/files
"""
import argparse, hashlib, unicodedata as ud, re, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rapidfuzz.distance import Levenshtein

P=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--predictions',type=Path,required=True)
args=parser.parse_args()
assert hashlib.sha256(args.data.read_bytes()).hexdigest()=='a9cea1797676542aa86715c49a202637f05970a1abf07a6739830219cd81a5c8'
normalize=lambda x:ud.normalize('NFC',x).strip()
df=pd.read_csv(args.data,dtype=str,keep_default_na=False)
test=df.loc[df.split=='test',['id','arabizi','arabic','group_id']].copy()
assert len(test)==281 and test.id.is_unique
assert test.arabic.map(normalize).str.len().sum()==1321
models={'ChatGPT':'chatgpt_zeroshot.txt','Gemini':'gemini_zeroshot.csv','DeepSeek':'deepseek_zeroshot.txt'}
rows=[]
for m,f in models.items():
    p=pd.read_csv(args.predictions/f,dtype=str,keep_default_na=False)
    assert list(p.columns)==['id','prediction'] and p.id.is_unique and list(p.id)==list(test.id)
    a=test.merge(p,on='id',validate='one_to_one'); a['model']=m
    a['prediction']=a.prediction.map(normalize); a['arabic']=a.arabic.map(normalize)
    a['edit_distance']=[Levenshtein.distance(x,y) for x,y in zip(a.prediction,a.arabic)]
    a['exact_match']=a.edit_distance.eq(0); a['reference_characters']=a.arabic.str.len(); rows.append(a)
s=pd.concat(rows,ignore_index=True); s.to_csv(P/'llm_scored.csv',index=False)
def aggregate(frame):
    a=frame.agg(n=('id','size'),match=('exact_match','sum'),ed=('edit_distance','sum'),chars=('reference_characters','sum'))
    return a
summary=s.groupby('model').agg(n=('id','size'),match=('exact_match','sum'),ed=('edit_distance','sum'),chars=('reference_characters','sum'))
summary['em_pct']=100*summary.match/summary.n; summary['cer_pct']=100*summary.ed/summary.chars
summary.to_csv(P/'llm_summary.csv')
s['has_digit']=s.arabizi.str.contains('[0-9]'); s['long']=s.arabizi.str.len().gt(6)
for subgroup in ['has_digit','long']:
    a=s.groupby(['model',subgroup]).agg(n=('id','size'),match=('exact_match','sum'),ed=('edit_distance','sum'),chars=('reference_characters','sum'))
    a['em_pct']=100*a.match/a.n; a['cer_pct']=100*a.ed/a.chars; a.to_csv(P/f'llm_{subgroup}.csv')
# Paired cluster bootstrap, sampling whole preassigned spelling groups.
a=s.groupby(['group_id','model']).agg(n=('id','size'),match=('exact_match','sum'),ed=('edit_distance','sum'),chars=('reference_characters','sum')).unstack('model')
rng=np.random.default_rng(42); ix=rng.integers(0,len(a),size=(10000,len(a))); z=pd.DataFrame(a.to_numpy()[ix].sum(1),columns=a.columns)
ci=[]
for m in models:
    em=100*z['match',m]/z['n',m]; cer=100*z['ed',m]/z['chars',m]
    ci.append([m,*np.quantile(em,[.025,.975]),*np.quantile(cer,[.025,.975])])
for m in ['ChatGPT','DeepSeek']:
    em=100*(z['match','Gemini']/z['n','Gemini']-z['match',m]/z['n',m]); cer=100*(z['ed','Gemini']/z['chars','Gemini']-z['ed',m]/z['chars',m])
    ci.append(['Gemini minus '+m,*np.quantile(em,[.025,.975]),*np.quantile(cer,[.025,.975])])
pd.DataFrame(ci,columns=['comparison','em_low','em_high','cer_low','cer_high']).to_csv(P/'llm_group_bootstrap.csv',index=False)
# Training curves transcribed from executed notebook logs, greedy validation.
curves=pd.read_csv(P/'training_curves.csv')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(6.8,2.4),layout='constrained')
for k,(stage,g) in enumerate(curves.groupby('stage',sort=False)):
    for model,h in g.groupby('model',sort=False):
        ax[k].plot(h.epoch,h.cer,marker='o',ms=3,lw=1.4,label=model)
    ax[k].set(title=stage,xlabel='Epoch',ylabel='Validation CER (%)'); ax[k].grid(alpha=.22); ax[k].set_xticks(sorted(g.epoch.unique()))
    ax[k].legend(frameon=False,fontsize=8)
fig.savefig(P.parent/'figures'/'recurrent_curves.pdf'); plt.close(fig)
print(summary.to_string()); print('Groups:',len(a))
