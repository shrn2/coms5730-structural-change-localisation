from pathlib import Path
import argparse, json
import numpy as np
from scipy.io import loadmat


def summarize_mat(path):
    try:
        m = loadmat(path, squeeze_me=True, struct_as_record=False)
        info = {}
        for k,v in m.items():
            if k.startswith('__'): continue
            if isinstance(v,np.ndarray): info[k]={'shape':list(v.shape),'dtype':str(v.dtype)}
            else: info[k]={'type':type(v).__name__}
        return info
    except Exception as e:
        return {'ERROR':str(e)}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--raw',default='data/raw'); args=ap.parse_args()
    files=sorted(p for p in Path(args.raw).rglob('*') if p.is_file())
    out=[]
    print(f'Found {len(files)} files')
    for p in files:
        item={'file':str(p),'size_bytes':p.stat().st_size}
        if p.suffix.lower()=='.mat': item['mat_variables']=summarize_mat(p)
        out.append(item)
        print('\n',p)
        for k,v in item.get('mat_variables',{}).items(): print(' ',k,v)
    Path('data/interim').mkdir(parents=True,exist_ok=True)
    Path('data/interim/dataset_inventory.json').write_text(json.dumps(out,indent=2))
    print('\nSaved data/interim/dataset_inventory.json')

if __name__=='__main__': main()
