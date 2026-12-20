"""One intervention on the validation set: zero the added feature at inference only."""
from model import *

def run():
    X,y,ids=data('val')
    d=torch.load(CKPT/'hip_delta.pt',map_location='cpu',weights_only=True)
    model=ActionMLP(d['features'])
    model.load_state_dict(d['state'])
    x=tensor(X,100,d['scale']);x[...,99]=0
    p,w=predict(model,x);s=scores(y,p)
    write_csv(OUT/'zero_hip_val.csv',details(ids,y,p,w))
    save_json(OUT/'zero_hip_val.json',s)
    print('Diagnostic only / validation (hip_delta, delta=0):',s['correct'], '/',s['n'])
if __name__=='__main__':run()
