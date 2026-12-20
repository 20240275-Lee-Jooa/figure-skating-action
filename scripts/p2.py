from core import *
def run():
    SET.mkdir(parents=True,exist_ok=True)
    rows=table()
    for split in ('train','val','test'):
        selected=[r for r in rows if r['split']==split]
        if not selected:
            (SET/(split+'.npz')).unlink(missing_ok=True)
            continue
        ids=[r['id'] for r in selected]
        x=np.stack([windows(np.load(CLEAN/(v+'.npy'),allow_pickle=False))for v in ids])
        y=np.array([LABELS[r['label']]for r in selected],dtype='int64')
        np.savez_compressed(SET/(split+'.npz'),X=x,y=y,ids=ids,digest=hashdata(selected))
        print(split,len(ids),'videos,',len(ids)*3,'windows')
if __name__=='__main__':run()
