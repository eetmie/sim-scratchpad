"""Models on the recorded real human drive, no machine involved: their commands beside the human's."""
import sys, json, numpy as np, torch, av
T="/home/joel/IsaacLab/scripts/sim-scratchpad-loop/training"; sys.path[:0]=[T,T+"/..",T+"/real_audit"]
import load
from policy_server import Policy
from inputs import PREFIX, policy_image
L="/home/joel/IsaacLab/scripts/sim-scratchpad-loop/logs/act/"
M={"old":"cabin_arm_noisy_changed","v2":"v2_cabin_arm","v3":"v3_cabin_arm"}
import os
models={k:Policy(f"{L}{v}/checkpoints/last/pretrained_model_ema") for k,v in M.items() if os.path.isdir(f"{L}{v}")}
SIGN=np.array([1,-1,-1,1]); OFF=np.array([0,0,-0.02813,0.00355]); EVERY,STEPS=5,15
def video(ep,cam):
    with av.open(str(load.REAL/ep/f"{cam}.ir.av1.mkv")) as v:
        return np.stack([policy_image(n,f.to_ndarray(format="gray"))[0] for n in [("cabin" if cam=="cam2" else "arm")] for f in v.decode(video=0)])
rng=np.random.default_rng(0); store={}
for e in load.real_episodes():
    cab,arm=video(e["name"],"cam2"),video(e["name"],"cam1")
    q=np.unwrap(e["q"],axis=0)+OFF; h=e["req"]*SIGN; n=min(len(q),len(cab),len(arm)); at=np.arange(0,n-STEPS,EVERY); wrong=rng.permutation(at)
    print(e["name"],"rows",len(q),"video",len(cab),len(arm),"frame idx",e["frame"][:2],e["frame"][-1],flush=True)
    human=np.array([h[i:i+STEPS].mean(0) for i in at]); store[e["name"]+"/human"]=human; store[e["name"]+"/q"]=q[at]
    for tag,pick,gain in (("",at,1),("_dimmed",at,1/1.9),("_wrongimg",wrong,1)):
        for k,p in models.items():
            if tag and k!="v3": continue
            out=[]
            for a in range(0,len(at),32):
                i,j=at[a:a+32],pick[a:a+32]
                def im(x): return (torch.from_numpy(x[j]).float()*gain/255)[:,None].expand(-1,3,-1,-1)
                b={PREFIX+"cabin":im(cab),PREFIX+"arm":im(arm),"observation.state":torch.from_numpy(q[i][:,1:].astype(np.float32))}
                b=p.before({n_:v for n_,v in b.items()})
                with torch.no_grad(): out.append(p.after(p.policy.predict_action_chunk(b))[:,:STEPS].float().cpu().numpy().mean(1))
            store[f"{e['name']}/{k}{tag}"]=np.concatenate(out)
np.savez("/home/joel/IsaacLab/scripts/sim-scratchpad-loop/logs/loop/real_replay/real_replay.npz",**store)
eps=[k[:-6] for k in store if k.endswith("/human")]
H=np.concatenate([store[e+"/human"] for e in eps])
for k in [*models,"v3_dimmed","v3_wrongimg"]:
    A=np.concatenate([store[f"{e}/{k}"] for e in eps]); r=[]
    for j in range(4):
        on=np.abs(H[:,j])>.3; r.append(f"{load.AXES[j]} r {np.corrcoef(A[:,j],H[:,j])[0,1]:+.2f} same {np.mean(A[on,j]*np.sign(H[on,j])>.15):.0%} opp {np.mean(A[on,j]*np.sign(H[on,j])<-.15):.0%}")
    print(f"{k:12s}"," | ".join(r), "| active model %s human %s"%((np.abs(A)>.3).mean(0).round(2),(np.abs(H)>.3).mean(0).round(2)))
