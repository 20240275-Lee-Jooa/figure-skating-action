from core import *
def run():
    rows=table();CLEAN.mkdir(exist_ok=True,parents=True)
    missing=[r['id']for r in rows if not (RAW/(r['id']+'.npz')).exists()]
    if missing:raise FileNotFoundError('Missing raw_keypoints: '+', '.join(missing))
    qc=[];seen=set()
    for r in rows:
        k=r['id']
        with np.load(RAW/(k+'.npz'),allow_pickle=False) as z:
            if not np.isclose(float(z['center']),float(r['center_sec'])):raise ValueError('Center inconsistent: '+k)
            x,qa=prepare(z)
        d=hashlib.sha256(x.tobytes()).hexdigest()
        if d in seen:raise ValueError('Repeated motion: '+k)
        seen.add(d);np.save(CLEAN/(k+'.npy'),x)
        qc.append(dict(**r,**qa))
    write_csv(OUT/'quality.csv',qc)
    print(len(rows),'clips processed. See results/quality.csv')
if __name__=='__main__':run()
