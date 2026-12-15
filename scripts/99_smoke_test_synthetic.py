from pathlib import Path
import numpy as np, pandas as pd, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.feature_engineering import build_feature_table

def make_state(rng,fs,duration,position,mass,reference=False):
    t=np.arange(int(fs*duration))/fs; base=[4.8,15.1,29.7]; shift=0 if reference else -0.002*mass*(position/120); data=[]
    for s,g in enumerate([1.0,1.2,0.9,1.1]):
        x=np.zeros(len(t))
        for k,f in enumerate(base): x += g*(1+0.1*k)*(1+0.001*position*s)*np.sin(2*np.pi*(f+shift*(k+1))*t+rng.uniform(0,2*np.pi))
        x += 0.35*rng.normal(size=len(t)); data.append(x)
    return np.column_stack(data)

def main():
    rng=np.random.default_rng(5730); fs=200.; tables=[]
    for day in [1,2,3]:
        acc=make_state(rng,fs,40,0,0,True); tables.append(build_feature_table(acc,{'state_id':f'ref{day}','day':day,'position_cm':np.nan,'mass_g':np.nan,'is_reference':1},fs=fs,window_seconds=5,overlap=.5,fmax=80))
    for p in [40,60,80,100,120]:
        for m in [1,5,10,25,50]:
            acc=make_state(rng,fs,40,p,m,False); tables.append(build_feature_table(acc,{'state_id':f'p{p}_m{m}','day':1+(p//20)%3,'position_cm':p,'mass_g':m,'is_reference':0},fs=fs,window_seconds=5,overlap=.5,fmax=80))
    out=pd.concat(tables,ignore_index=True); Path('data/processed').mkdir(parents=True,exist_ok=True); out.to_csv('data/processed/features_synthetic.csv',index=False)
    print('Saved synthetic smoke-test features:',out.shape)
if __name__=='__main__': main()
