"""Build the training and test files. See training/README.md for the downloads.
Usage: python prepare_data.py <app folder> <work folder>
Labels: 0 Hate, 1 Normal, 2 Offensive, 3 "not hate" (Normal or Offensive, unknown).
"""
import sys,json,pandas as pd
sys.path.insert(0,sys.argv[1]); from common import clean_text
from collections import Counter
app=sys.argv[1]; S=sys.argv[2]; m={'hatespeech':0,'normal':1,'offensive':2}
raw=json.load(open(S+'/hatexplain.json')); tie={k for k,s in raw.items() if len({a['label'] for a in s['annotators']})==3}
hx={s:pd.read_csv(f'{app}/data/{s}.csv') for s in('train','val','test')}
for s in hx: hx[s]['clean']=hx[s].text.map(clean_text); hx[s]['tie']=hx[s].post_id.isin(tie)
dy=pd.read_csv(S+'/dyna.csv'); dy['clean']=dy.text.map(clean_text); dy['y']=dy.label.map({'hate':0,'nothate':3}) # 3 = not hate, Normal or Offensive unknown
hc=pd.read_csv(S+'/hatecheck.csv'); hc['clean']=hc.test_case.map(clean_text)
c=pd.read_parquet(S+'/civil.parquet'); c=c[c.text.str.split().str.len().between(2,45)]
off=c[(c[['toxicity','insult','threat']].max(axis=1)>=.6)&(c.identity_attack<.15)]; thr=off[off.threat>=.5]
cv=pd.concat([thr.assign(y=2),off.drop(thr.index).sample(7000,random_state=1).assign(y=2),c[c.identity_attack>=.6].pipe(lambda d:d.sample(min(2000,len(d)),random_state=1)).assign(y=0),c[c[['toxicity','insult','threat','identity_attack']].max(axis=1)==0].sample(6000,random_state=1).assign(y=1)])
cv['clean']=cv.text.map(clean_text)
h=hx['train'][~hx['train'].tie]
parts=[h.assign(y=h.label,src='hx'),dy[dy.split=='train'].assign(src='dyna'),cv.assign(src='civil')]
tr=pd.concat([p[['clean','y','src']] for p in parts]); tr=tr[tr.clean.str.len()>0]
held=set(hx['val'].clean)|set(hx['test'].clean)|set(dy[dy.split!='train'].clean)|set(hc.clean)
n=len(tr); tr=tr[~tr.clean.isin(held)]; print('removed overlap with tests',n-len(tr))
tr=tr.drop_duplicates('clean').sample(frac=1,random_state=1); tr.to_json(S+'/train.jsonl',orient='records',lines=True)
print(tr.groupby(['src','y']).size())
def out(d,y,name): pd.DataFrame({'clean':d.clean,'y':y}).to_json(f'{S}/{name}.jsonl',orient='records',lines=True); print(name,len(d))
out(hx['val'][~hx['val'].tie],hx['val'][~hx['val'].tie].label,'hx_val'); out(hx['test'],hx['test'].label,'hx_test')
out(dy[dy.split=='dev'],dy[dy.split=='dev'].y,'dy_dev'); out(dy[dy.split=='test'],dy[dy.split=='test'].y,'dy_test')
print('phrases in train', {p:int(tr.clean.str.contains(p,regex=False).sum()) for p in ['cruel people','bad people','i hate you','not beautiful']}, 'exact', int(tr.clean.isin(['muslims are cruel people','muslims are bad people','i hate you','you are not beautiful']).sum()))
