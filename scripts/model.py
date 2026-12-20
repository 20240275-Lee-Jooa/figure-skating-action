from core import *
import torch
from torch import nn
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
torch.set_num_threads(1)

class ActionMLP(nn.Module):
    """Architecture from Week 12, slide 41. Expects (batch,30,99) or 100/101 features per frame."""
    def __init__(self,n_features=99,num_classes=3):
        super().__init__()
        self.network=nn.Sequential(nn.Flatten(),nn.Linear(30*n_features,128),nn.ReLU(),
                                   nn.Linear(128,64),nn.ReLU(),nn.Linear(64,num_classes))
    def forward(self,x):return self.network(x)

def data(split):
    part=[r for r in table() if r['split']==split]
    with np.load(SET/(split+'.npz'),allow_pickle=False) as z:
        if str(z['digest'])!=hashdata(part):raise RuntimeError('Dataset changed: rerun p1_2 and p2.')
        return z['X'],z['y'],z['ids'].tolist()

def scores(y,p):
    pred=p.argmax(1)
    cm=confusion_matrix(y,pred,labels=[0,1,2])
    pre,rec,f1,_=precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
    return dict(n=len(y),correct=int(np.sum(y==pred)),accuracy=float(np.mean(y==pred)),macro_f1=float(f1.mean()),jump_recall=float(rec[1]),precision=pre.tolist(),recall=rec.tolist(),f1=f1.tolist(),matrix=cm.tolist())

def ankle(X):
    # Euclidean distance between the left and right ankles in 3D.
    return np.linalg.norm(X[...,81:84]-X[...,84:87],axis=-1)

def tensor(X,nfeat,scale):
    a=X[...,:min(nfeat,100)].copy()
    if nfeat>=100:a[...,99]/=scale[0]
    if nfeat==101:
        gap=(ankle(X)-scale[1])/scale[2]
        a=np.concatenate([a,gap[...,None]],axis=-1)
    return torch.tensor(a,dtype=torch.float32)

@torch.inference_mode()
def predict(model,X):
    model.eval()
    probs=model(X.flatten(0,1)).softmax(-1).reshape(X.shape[0],X.shape[1],3)
    return probs.mean(dim=1).numpy(),probs.numpy()

def plot_cm(stats,label,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,ax=plt.subplots(figsize=(5.8,4.5))
    cm=np.asarray(stats['matrix'])
    ConfusionMatrixDisplay(cm,display_labels=['Spiral','Jump','Ina Bauer']).plot(ax=ax,cmap='Blues',values_format='d',colorbar=False)
    ax.set_title(label,fontsize=14,pad=12)
    ax.set_xlabel('Predicted action');ax.set_ylabel('True action')
    fig.tight_layout();fig.savefig(dest,dpi=150);plt.close(fig)

def details(ids,y,prob,ws):
    rows=[]
    for k,t,p,w in zip(ids,y,prob,ws):
        c=int(p.argmax())
        rows.append(dict(id=k,actual=NAMES[int(t)],predicted=NAMES[c],confidence=round(float(p[c]),5),
                       correct=bool(c==int(t)),**{NAMES[j]:round(float(p[j]),5) for j in range(3)},
                       **{'w'+str(i+1):NAMES[int(z.argmax())] for i,z in enumerate(w)}))
    return rows
