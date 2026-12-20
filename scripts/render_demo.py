"""Render a silent action demo locally; source videos and output stay outside GitHub."""
from pathlib import Path
import argparse, json, csv, subprocess, os, shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
from core import ROOT, OUT, RAW, NAMES, table

KR=dict(Spiral='스파이럴',Jump='점프',InaBauer='이나바우어')
BG='#0D1C30'; PANE='#12263F'; WHITE='#F3F7FC'; MUTED='#A6BBD0'
GOOD='#65E4C3';BAD='#FF9C80';BLUE='#81BBFF';GRID='#203956'
LINE='#33506D'
@lru_cache(None)
def ft(n,b):
    nm='Bold' if b else 'Regular'
    for p in [os.getenv('SKATE_FONT_'+nm.upper()), '/usr/share/fonts/opentype/noto/NotoSansCJK-'+nm+'.ttc',
              'C:/Windows/Fonts/'+('malgunbd.ttf' if b else 'malgun.ttf'),'/System/Library/Fonts/AppleSDGothicNeo.ttc']:
        if p and Path(p).is_file():return ImageFont.truetype(p,n,index=(1 if 'NotoSansCJK' in p else 0))
    raise FileNotFoundError('Set SKATE_FONT_REGULAR and SKATE_FONT_BOLD to Korean font files.')

def panel(i,n,r,slow):
    pic=Image.new('RGB',(1280,720),BG);d=ImageDraw.Draw(pic)
    def put(x,y,s,fs=20,c=WHITE,b=False,align='lm'):
        d.text((x,y),str(s),font=ft(fs,b),fill=c,anchor=align)
    ok=r['actual']==r['predicted'];accent=GOOD if ok else BAD
    d.rectangle((811,0,1279,719),fill=PANE)
    for x in range(448,811,40):d.line((x,88,x,645),fill=GRID)
    for y in range(100,646,40):d.line((420,y,797,y),fill=GRID)
    put(433,42,'POSE   /   관절 추정',19,MUTED,True)
    put(783,42,r['id'],20,WHITE,True,'rm')
    d.line((430,74,786,74),fill=LINE)
    put(433,674,'분석 구간  ·  0.5배속' if slow else '전체 동작  ·  원래 속도',20,WHITE,True)
    put(783,674,'REPLAY' if slow else '1.0×',19,BLUE,True,'rm')
    put(852,52,'피겨스케이팅 동작 분류',22,WHITE,True)
    put(1237,52,f'{i:02d} / {n:02d}',20,MUTED,True,'rm')
    d.line((852,98,1238,98),fill=LINE,width=2)
    put(852,151,'실제 동작',21,MUTED)
    put(1236,149,KR[r['actual']],34,WHITE,True,'rm')
    put(852,237,'모델 예측',21,MUTED)
    put(852,305,KR[r['predicted']],49,accent,True)
    d.rounded_rectangle((1134,283,1237,332),radius=10,fill=accent)
    put(1185,307,'정답' if ok else '오분류',23,BG,True,'mm')
    d.line((852,370,1238,370),fill=LINE,width=2)
    put(852,412,'영상별 예측 확률',20,MUTED,True)
    for j,k in enumerate(NAMES):
        y=463+j*74;col=accent if r['predicted']==k else BLUE
        put(852,y,KR[k],22,WHITE,r['predicted']==k)
        put(1238,y,f'{float(r[k]):.1%}',22,col,True,'rm')
        d.rounded_rectangle((852,y+23,1238,y+32),4,fill=LINE)
        w=round(float(r[k])*386)
        if w:d.rounded_rectangle((852,y+23,852+w,y+32),min(4,w//2),fill=col)
    return np.asarray(pic).copy()

def overlay(frame,pts,bg):
    import cv2
    # Points refer to the correctly oriented, uncropped portrait video.
    a=np.rint(pts[:,:2]*[405.,720.]).astype('i')
    frame=cv2.resize(frame,(405,720),interpolation=cv2.INTER_AREA)
    # Obscure the head before export, including a margin for pose jitter.
    cx,cy=np.rint(a[:11].mean(axis=0)).astype(int)
    x0,x1=max(0,cx-79),min(405,cx+79); y0,y1=max(0,cy-87),min(720,cy+78)
    if x1>x0 and y1>y0:
        area=frame[y0:y1,x0:x1]
        block=cv2.resize(cv2.resize(area,(5,5),interpolation=cv2.INTER_AREA),(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)
        mask=np.zeros((y1-y0,x1-x0),dtype='uint8')
        cv2.ellipse(mask,(cx-x0,cy-y0),(75,74),0,0,360,255,-1)
        area[mask>0]=block[mask>0]
    bg[:,:405]=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    # 2-D location in the video. Do not draw an extrapolated face above the image.
    pts_xy=np.rint((a-[202,360])*.79+[605,359]).astype('i')
    canvas=bg[86:643,410:804]
    pts_xy-=[410,86]
    c1=(102,222,214);c2=(126,178,255);base=(228,237,249)
    for route,col in [([11,12,24,23,11],base),([11,13,15],c1),([23,25,27,31],c1),([12,14,16],c2),([24,26,28,32],c2)]:
        for t,u in zip(route[:-1],route[1:]):
            if min(pts[t,2],pts[u,2])<.3:continue
            cv2.line(canvas,tuple(pts_xy[t]),tuple(pts_xy[u]),col,5,cv2.LINE_AA)
    for j in [11,12,13,14,15,16,23,24,25,26,27,28,31,32]:
        if pts[j,2]>=.30:
            pt=tuple(pts_xy[j])
            cv2.circle(canvas,pt,7,base,-1,cv2.LINE_AA);cv2.circle(canvas,pt,4,(22,51,80),-1,cv2.LINE_AA)
    if cy>0:cv2.circle(canvas,tuple(np.rint(pts_xy[:11].mean(axis=0)).astype(int)),19,base,-1,cv2.LINE_AA)
    return bg

def track(path):
    import cv2,mediapipe as mp
    cap=cv2.VideoCapture(str(path));cap.set(cv2.CAP_PROP_ORIENTATION_AUTO,0)
    rot=0 if cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) else int(cap.get(cv2.CAP_PROP_ORIENTATION_META))%360
    frames=[];coords=[]
    with mp.solutions.pose.Pose(model_complexity=1,smooth_landmarks=False,min_detection_confidence=.45,min_tracking_confidence=.45) as pose:
        while True:
            ok,f=cap.read()
            if not ok:break
            if rot in (90,180,270):
                f=cv2.rotate(f,{90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[rot])
            h,w=f.shape[:2];sc=min(1,832./max(h,w))
            if abs(w/h-9/16)>.01:raise ValueError('The renderer expects portrait 9:16 test clips')
            im=cv2.resize(f,(round(w*sc),round(h*sc)),interpolation=cv2.INTER_AREA)
            frames.append(cv2.resize(f,(405,720),interpolation=cv2.INTER_AREA))
            pkt=pose.process(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
            if pkt.pose_landmarks and pkt.pose_world_landmarks:
                coords.append([[v.x,v.y,v.visibility]for v in pkt.pose_landmarks.landmark])
            else:coords.append(np.full((33,3),np.nan))
    cap.release()
    a=np.asarray(coords,dtype='f4')
    valid=np.flatnonzero(np.isfinite(a[:,0,0]))
    if len(valid)<.9*len(a):raise ValueError('Check missing pose detections')
    for j in np.flatnonzero(~np.isfinite(a[:,0,0])):a[j]=a[valid[np.argmin(abs(valid-j))]]
    return frames,a

def run(folder,dest):
    import cv2
    cv2.setNumThreads(1)
    if not shutil.which('ffmpeg'):raise RuntimeError('Install FFmpeg with libx264')
    if dest.resolve().is_relative_to(ROOT):raise ValueError('Output must be outside the repository')
    rows=list(csv.DictReader(open(OUT/'test.csv',encoding='utf8')))
    qa={r['id']:r for r in csv.DictReader(open(OUT/'quality.csv',encoding='utf8'))}
    assert {r['id'] for r in rows}=={r['id'] for r in table() if r['split']=='test'}
    assert len(rows)==12 and any(r['actual']!=r['predicted'] for r in rows)
    dest.parent.mkdir(exist_ok=True,parents=True)
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','30','-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
    count=0
    try:
        for i,r in enumerate(rows,1):
            k=r['id'];file=folder/(k+'.mp4')
            frames,pts=track(file)
            nf=len(frames);assert nf==int(qa[k]['decoded']) and float(qa[k]['fps'])==30
            t=np.load(RAW/(k+'.npz'))['time']
            a=int(np.argmin(abs(t-float(qa[k]['first_t']))));b=int(np.argmin(abs(t-float(qa[k]['last_t']))))
            print(k,round(count/30,2),a,b,flush=True)
            for slow,ids in [(False,list(range(nf))),(True,list(range(a,b+1)))]:
                base=panel(i,len(rows),r,slow)
                for j,idx in enumerate(ids):
                    img=overlay(frames[idx],pts[idx],base.copy())
                    cv2.line(img,(0,716),(int(1280*(j+1)/len(ids)),716),(101,228,195) if slow else (129,187,255),5)
                    proc.stdin.write(img.tobytes());count+=1
                    if slow:proc.stdin.write(img.tobytes());count+=1
    finally:
        proc.stdin.close();rc=proc.wait()
    if rc:raise RuntimeError('FFmpeg failed')
    print('Total',count,'frames;',count/30,'seconds.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path);ap.add_argument('dest',type=Path)
    args=ap.parse_args();run(args.folder,args.dest)
