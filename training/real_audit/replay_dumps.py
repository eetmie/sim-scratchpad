"""When the human opens a closed bucket over the container: does v3 open too? Needs replay_policies.py first."""
import numpy as np, sys, av, cv2
sys.path[:0]=["/home/joel/IsaacLab/scripts/sim-scratchpad-loop/training/real_audit"]
import load
S="/home/joel/IsaacLab/scripts/sim-scratchpad-loop/logs/loop/real_replay/"
z=np.load(S+"real_replay.npz"); eps=sorted({k.split("/")[0] for k in z}); n=0; rows=[]
for e in eps:
    h,a,q=z[e+"/human"],z[e+"/v3"],np.degrees(z[e+"/q"]); s=q[:,3]; k=0
    while k<len(s):
        if s[k]>0:   # bucket closed; find where it passes -40 next, and the last moment it was above 0
            j=k
            while j<len(s) and s[j]>-40: j+=1
            if j>=len(s): break
            c=j
            while s[c]<0: c-=1
            w=slice(max(0,c-6),min(len(s),j+12)); o=a[w,3]<-.3
            rows.append((e,c*5,j*5,q[c,1],q[c,2],o.mean(),o.any(),a[w].mean(0).round(2),h[w].mean(0).round(2))); k=j
        k+=1
for r in rows: print(r[0][8:14],"t %.0f-%.0f s"%(r[1]/30,r[2]/30),"lift %.0f tilt %.0f"%(r[3],r[4]),"v3 opens in %.0f %% of it"%(100*r[5]),"v3",r[7],"you",r[8])
print("closed-bucket dumps",len(rows),"v3 opens at some point",sum(r[6] for r in rows))
tiles=[]
for e in eps:
    want=[r for r in rows if r[0]==e]; get={(r[1]+r[2])//2:None for r in want}
    with av.open(str(load.REAL/e/"cam2.ir.av1.mkv")) as v, av.open(str(load.REAL/e/"cam1.ir.av1.mkv")) as w:
        for i,(f,g) in enumerate(zip(v.decode(video=0),w.decode(video=0))):
            if i in get: t=np.hstack([cv2.resize(x.to_ndarray(format="gray"),(240,180),interpolation=cv2.INTER_AREA) for x in (f,g)]); cv2.putText(t,f"{e[8:14]} {i/30:.0f}s",(6,16),0,.45,255,1,cv2.LINE_AA); tiles.append(t)
while len(tiles)%3: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(S+"dumps_real.png",np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]))
