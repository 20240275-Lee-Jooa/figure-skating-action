"""Predict unseen clips or evaluate the frozen model on held-out test videos."""
from model import *
import argparse
def infer(x):
    selected=json.loads((OUT/'validation.json').read_text())['selected']
    ck=torch.load(CKPT/(selected+'.pt'),map_location='cpu',weights_only=True)
    if ck['classes']!=NAMES:raise ValueError('Incompatible label order')
    m=ActionMLP(ck['features']);m.load_state_dict(ck['state'])
    prob,win=predict(m,tensor(x,ck['features'],ck['scale']))
    return selected,prob,win

def run():
    if not any(r['split']=='test' for r in table()):
        raise SystemExit('No test data. For a single video use --id J01 or --video PATH.')
    x,y,ids=data('test');chosen,p,w=infer(x)
    stats=scores(y,p);stats['selected']=chosen
    write_csv(OUT/'test.csv',details(ids,y,p,w))
    save_json(OUT/'test.json',stats)
    save_json(OUT/'test_windows.json',{k:z.tolist()for k,z in zip(ids,w)})
    plot_cm(stats,chosen+' / test',OUT/'confusion_matrix.png')
    print('Held-out results:',stats)
    lines=['# 피겨스케이팅 동작 분류 결과','',f"선택한 모델: {chosen}. 테스트 {stats['n']}편 중 {stats['correct']}편 정답.",'',
           '| 모델 | 데이터 | 정확도 | Macro F1 | 점프 재현율 |','|---|---|---:|---:|---:|']
    validation=json.loads((OUT/'validation.json').read_text())
    for label,part,s in [('baseline','검증',validation['baseline']),('hip_delta','검증',validation['hip_delta']),('hip_ankle','검증',validation['hip_ankle']),(chosen,'테스트',stats)]:
        lines.append(f"| {label} | {part} | {s['accuracy']:.1%} | {s['macro_f1']:.3f} | {s['jump_recall']:.1%} |")
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    readme=ROOT/'README.md'
    if readme.exists():
        t=readme.read_text(encoding='utf-8').split('<!-- METRICS -->')[0]
        readme.write_text(t.rstrip()+'\n\n<!-- METRICS -->\n'+ '\n'.join(lines).replace('# 피겨스케이팅 동작 분류 결과','## 실측 결과')+'\n',encoding='utf-8')
    return stats

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--video',type=Path);ap.add_argument('--id');ap.add_argument('--center',type=float)
    opt=ap.parse_args()
    if opt.video or opt.id:
        if opt.video:z=extract(opt.video,opt.center)
        else:
            if opt.id not in [r['id']for r in table()]:raise ValueError('Unknown clip ID')
            z=np.load(RAW/(opt.id+'.npz'),allow_pickle=False)
        x,q=prepare(z);model,p,w=infer(windows(x)[None])
        print(model,NAMES[int(p[0].argmax())],dict(zip(NAMES,p[0].tolist())))
    else:run()
