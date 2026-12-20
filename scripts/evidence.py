"""Descriptive evidence for the report. No effect on training or evaluation."""
from core import *

def run():
    records=[]
    timing=[]
    frames=0
    for r in table():
        k=r['id'];x=np.load(CLEAN/(k+'.npy'))
        g=np.linalg.norm(x[:,81:84]-x[:,84:87],axis=1)
        pos=np.cumsum(x[:,99])
        records.append(dict(id=k,split=r['split'],label=r['label'],ankle_median=round(float(np.median(g)),5),
            **{'ankle_w'+str(i+1):round(float(np.median(g[j:j+30])),5) for i,j in enumerate((0,15,30))},
            hip_range=round(float(np.ptp(pos)),5)))
    write_csv(OUT/'feature_summary.csv',records)
    quality={r['id']:r for r in csv.DictReader(open(OUT/'quality.csv',encoding='utf8'))}
    for r in csv.DictReader(open(OUT/'test.csv',encoding='utf8')):
        k=r['id'];q=quality[k];info=np.load(RAW/(k+'.npz'));t=info['time']
        a,b=[int(np.argmin(abs(t-float(q[f]))))for f in ('first_t','last_t')]
        end=frames+len(t)+2*(b-a+1)
        timing.append(dict(id=k,start_sec=round(frames/30,3),replay_sec=round((frames+len(t))/30,3),
                     end_sec=round(end/30,3),actual=r['actual'],predicted=r['predicted'],match=r['correct']))
        frames=end
    write_csv(OUT/'demo_timeline.csv',timing)
if __name__=='__main__':run()
