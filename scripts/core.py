"""Video-level split and MediaPipe pose preprocessing. All file paths relative to repo."""
from pathlib import Path
import csv, json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
RAW = DATA/'raw_keypoints'
CLEAN = DATA/'processed'
SET = DATA/'dataset'
OUT = ROOT/'results'
CKPT = ROOT/'checkpoints'
LABELS = json.loads((DATA/'labels.json').read_text(encoding='utf-8'))
NAMES = [v for v in sorted(LABELS,key=LABELS.get)]
CLIP,WINDOW,STRIDE = 60,30,15

def table():
    with open(DATA/'manifest.csv',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    ids, sessions=set(),{}
    assert list(LABELS.values())==[0,1,2]
    for r in rows:
        k,s=r['id'],r['split']
        if not (k.isalnum() and k.isascii() and k not in ids and s in ('train','val','test') and r['label'] in LABELS):
            raise ValueError(f'Invalid manifest: {r}')
        if not r['session'] or sessions.setdefault(r['session'],s)!=s:
            raise ValueError('A recording session crosses the split boundary: '+r['session'])
        ids.add(k)
    for lab in NAMES:
        for split in set(r['split'] for r in rows) | {'train','val'}:
            if not any(r['label']==lab and r['split']==split for r in rows):
                raise ValueError(f'Missing {split} class {lab}')
        if sum(r['label']==lab for r in rows)<5: raise ValueError('Fewer than 5 videos for '+lab)
    return rows

def write_csv(dest, rows):
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open('w', encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def save_json(dest,obj):
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def hashdata(rows):
    h=hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r,sort_keys=True).encode())
        z=np.load(RAW/(r['id']+'.npz'),allow_pickle=False)
        for k in ('xyz','hip','fps','q','time','center'):h.update(z[k].tobytes())
    return h.hexdigest()

def pack(xyz,img,time,fps,center=None):
    t=np.asarray(time,dtype='f8')
    if len(t)<2:raise ValueError('Video has too few frames.')
    t=t-t[0]
    if not np.all(np.diff(t)>0):t=np.arange(len(t),dtype='f8')/fps
    if center is None:center=t[-1]/2
    return dict(xyz=np.asarray(xyz,dtype='f4'),time=t,fps=np.float64(fps),center=np.float64(center),
                hip=img[:,[23,24],1].mean(axis=1),q=img[:,[11,12,23,24,25,26,27,28],2].mean(axis=1))

def extract(path,center=None):
    """Pose only. Decode each recording separately and use actual presentation times."""
    import cv2,mediapipe as mp
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS)
    # Apply the phone rotation tag exactly once: the FFmpeg backend defaults vary.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    rot=0 if cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) else int(cap.get(cv2.CAP_PROP_ORIENTATION_META))%360
    if not cap.isOpened() or not (5<=fps<=241):raise ValueError('Unreadable video or FPS: '+str(path))
    xy=[];xyz=[];t=[]
    with mp.solutions.pose.Pose(static_image_mode=False,model_complexity=1,smooth_landmarks=False,
                   min_detection_confidence=.45,min_tracking_confidence=.45) as pose:
        while True:
            ok,f=cap.read()
            if not ok:break
            if rot in (90,180,270):
                f=cv2.rotate(f,{90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[rot])
            h,w=f.shape[:2];sc=min(1,832./max(h,w))
            rgb=cv2.cvtColor(cv2.resize(f,(round(w*sc),round(h*sc)),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            t.append(cap.get(cv2.CAP_PROP_POS_MSEC)*.001)
            pkt=pose.process(rgb)
            if pkt.pose_landmarks and pkt.pose_world_landmarks:
                xy.append([[v.x,v.y,v.visibility] for v in pkt.pose_landmarks.landmark])
                xyz.append([[v.x,v.y,v.z] for v in pkt.pose_world_landmarks.landmark])
            else:
                xy.append(np.full((33,3),np.nan));xyz.append(np.full((33,3),np.nan))
    cap.release()
    return pack(xyz,np.array(xy,dtype='f4'),t,fps,center)

def prepare(z):
    """60 time samples: a marked two-second interval, or the full clip if shorter."""
    x=z['xyz'];n=len(x);tm=z['time'];mid=float(z['center'])
    if x.shape!=(n,33,3) or not np.all(np.diff(tm)>0):raise ValueError('Bad pose array or frame times')
    a=np.column_stack((x.reshape(n,99),z['hip']))
    valid=np.isfinite(a).all(axis=1)
    t=mid+(np.arange(CLIP)-(CLIP-1)/2)/30
    short=bool(tm[-1]-tm[0] < (CLIP-1)/30-1e-5)
    if short:
        if tm[-1]-tm[0]<.9:raise ValueError("At least 0.9 s of movement is required")
        t=np.linspace(tm[0],tm[-1],CLIP)
    idx=np.flatnonzero(valid)
    if not len(idx) or t[0]<tm[idx[0]]-1e-5 or t[-1]>tm[idx[-1]]+1e-5:
        raise ValueError('Interval outside observed pose range. Check --center.')
    lo,hi=np.searchsorted(tm,t[0]-1e-7),np.searchsorted(tm,t[-1]+1e-7,side="right")
    good=valid[lo:hi]
    gap=int(np.diff(np.r_[-1,np.flatnonzero(good),len(good)]).max()-1)
    support=tm[idx];u=max(0,np.searchsorted(support,t[0])-1);v=np.searchsorted(support,t[-1])+1
    if not len(good) or good.mean()<.9 or np.max(np.diff(support[u:v]))>.2:
        raise ValueError('Large pose gap; inspect the chosen interval')
    b=np.stack([np.interp(t,support,col[idx]) for col in a.T],axis=1).astype('f4')
    delta=np.diff(b[:,99],prepend=b[0,99])
    q=dict(mode="full_short" if short else "center_2s",first_t=round(float(t[0]),6),last_t=round(float(t[-1]),6),decoded=n,found=int(valid.sum()),fps=round(float(z['fps']),3),gap_max=gap,
           in_band=len(good),missing_in_band=int((~good).sum()),visibility=round(float(np.nanmean(z['q'][lo:hi])),4),
           hip_span=round(float(np.ptp(b[:,99])),5))
    return np.column_stack((b[:,:99],delta)).astype('f4'),q

def windows(feat):
    x=np.stack([feat[i:i+WINDOW] for i in range(0,len(feat)-WINDOW+1,STRIDE)])
    assert x.shape==(3,30,100) and np.isfinite(x).all()
    return x
