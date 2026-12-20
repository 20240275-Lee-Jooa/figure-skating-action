"""Diagnostic: keep model shape, starting weights, shuffled batches and epoch fixed in each pair.
No checkpoint selection, test access, or overwriting the candidate models.
"""
from model import *

def run():
    x,y,_=data('train');v,t,ids=data('val')
    spec=json.loads((OUT/'validation.json').read_text())['hip_ankle']
    scale=spec['scale'];epoch=spec['epoch']
    rows=[]
    torch.use_deterministic_algorithms(True)
    for seed in range(42,47):
        for mode in ('xyz_only','hip_only','both'):
            X=tensor(x,101,scale).flatten(0,1);V=tensor(v,101,scale)
            if mode!='both':X[...,100]=0;V[...,100]=0
            if mode=='xyz_only':X[...,99]=0;V[...,99]=0
            target=torch.from_numpy(np.repeat(y,3))
            torch.manual_seed(seed)
            model=ActionMLP(101);optim=torch.optim.Adam(model.parameters(),lr=.001)
            lossfn=nn.CrossEntropyLoss();gen=torch.Generator().manual_seed(seed)
            for _ in range(epoch):
                for batch in torch.randperm(len(target),generator=gen).split(16):
                    optim.zero_grad()
                    loss=lossfn(model(X[batch]),target[batch])
                    loss.backward();optim.step()
            prob,windows_=predict(model,V);s=scores(t,prob)
            missed=' '.join(k for k,a,b in zip(ids,t,prob.argmax(axis=1))if a!=b)
            rows.append(dict(seed=seed,mask=mode,epoch=epoch,correct=s['correct'],
                             macro_f1=round(s['macro_f1'],5),errors=missed))
    write_csv(OUT/'control.csv',rows)
    for mode in ('xyz_only','hip_only','both'):
        print('Validation / paired control:',mode, [r['correct'] for r in rows if r['mask']==mode])
if __name__=='__main__':run()
