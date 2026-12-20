"""Validation-only selection. This script never opens the test split."""
from model import *
import copy
SEED=42
EPOCHS=30
def fit(name,dim,tr,va):
    torch.manual_seed(SEED);torch.use_deterministic_algorithms(True)
    X,y,_=tr;V,t,ids=va
    # Same 3 windows per video; use only the training set to scale the new scalar.
    scale=[max(float(np.std(X[...,99])),1e-6)] if dim>=100 else []
    if dim==101:scale.extend([float(ankle(X).mean()),max(float(ankle(X).std()),1e-6)])
    data_x=tensor(X,dim,scale).flatten(0,1);target=torch.from_numpy(np.repeat(y,3))
    val_x=tensor(V,dim,scale)
    model=ActionMLP(dim);optim=torch.optim.Adam(model.parameters(),lr=.001)
    lossfn=nn.CrossEntropyLoss()
    rng=torch.Generator().manual_seed(SEED)
    best=None;hist=[]
    for epoch in range(1,EPOCHS+1):
        model.train();total=0
        for group in torch.randperm(len(target),generator=rng).split(16):
            optim.zero_grad()
            loss=lossfn(model(data_x[group]),target[group])
            loss.backward();optim.step();total+=float(loss.detach())*len(group)
        probs,ws=predict(model,val_x)
        stat=scores(t,probs)
        logloss=float(-np.log(np.clip(probs[np.arange(len(t)),t],1e-9,1.)).mean())
        trainp,_=predict(model,tensor(X,dim,scale))
        trainacc=scores(y,trainp)['accuracy']
        hist.append(dict(epoch=epoch,train_loss=total/len(target),train_accuracy=trainacc,
                         val_video_nll=logloss,val_accuracy=stat['accuracy'],val_macro_f1=stat['macro_f1']))
        # On ties use the earliest epoch, to avoid unnecessary fitting.
        if best is None or stat['macro_f1']>best['macro_f1']:
            best=dict(epoch=epoch,scale=scale,features=dim,name=name,**stat)
            state=copy.deepcopy(model.state_dict());predrows=details(ids,t,probs,ws)
    torch.save(dict(state=state,features=dim,scale=scale,classes=NAMES,epoch=best['epoch'],name=name),CKPT/(name+'.pt'))
    write_csv(OUT/(name+'_history.csv'),hist);write_csv(OUT/(name+'_val.csv'),predrows)
    plot_cm(best,name+' / validation',OUT/(name+'_val.png'))
    return best,hist

def run():
    OUT.mkdir(parents=True,exist_ok=True);CKPT.mkdir(parents=True,exist_ok=True)
    tr=data('train');va=data('val')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,3.7));summary={}
    for name,dim,col in [('baseline',99,'#0067b0'),('hip_delta',100,'#d5612a'),('hip_ankle',101,'#008778')]:
        b,hist=fit(name,dim,tr,va);summary[name]=b
        for a,key,title in zip(ax,['train_loss','val_macro_f1'],['Training loss / window','Validation Macro F1 / video']):
            a.plot(range(1,EPOCHS+1),[z[key]for z in hist],label=name,color=col)
            a.set_title(title);a.set_xlabel('Epoch');a.grid(alpha=.15);a.legend()
    ax[1].set_ylim(-.03,1.04);fig.tight_layout();fig.savefig(OUT/'learning.png',dpi=150);plt.close(fig)
    selected=max(summary,key=lambda k:(summary[k]['macro_f1'],summary[k]['jump_recall'],-summary[k]['features']))
    summary['selected']=selected;summary['seed']=SEED
    save_json(OUT/'validation.json',summary)
    print('Validation:',[(k,round(summary[k]['macro_f1'],4))for k in ('baseline','hip_delta','hip_ankle')],'selected:',selected)
if __name__=='__main__':run()
