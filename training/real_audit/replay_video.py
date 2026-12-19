"""Agreement by pose, and a video of the real drive with the human's and v3's commands. Needs replay_policies.py first."""
import numpy as np, sys, av, cv2, subprocess
sys.path[:0]=["/home/joel/IsaacLab/scripts/sim-scratchpad-loop/training/real_audit"]
import load
S="/home/joel/IsaacLab/scripts/sim-scratchpad-loop/logs/loop/real_replay/"
z=np.load(S+"real_replay.npz"); eps=sorted({k.split("/")[0] for k in z})
h=np.concatenate([z[e+"/human"] for e in eps]); a=np.concatenate([z[e+"/v3"] for e in eps]); q=np.degrees(np.concatenate([z[e+"/q"] for e in eps]))
idle=lambda x:(np.abs(x)<.3).all(1)
print("all valves in dead zone: human %.0f %%, v3 %.0f %%; v3 idle while human drives %.0f %%"%(100*idle(h).mean(),100*idle(a).mean(),100*(idle(a)&~idle(h)).mean()))
dom=np.abs(h).argmax(1)
for name,m in (("bucket low (lift > -20 deg)",q[:,1]>-20),("bucket up (lift < -30 deg)",q[:,1]<-30),("tilt beyond the sim's 30-115 deg",(q[:,2]<30)|(q[:,2]>115)),("scoop beyond the sim's -88..22 deg",(q[:,3]<-88)|(q[:,3]>22)),("inside the sim's range",(q[:,2]>30)&(q[:,2]<115)&(q[:,3]>-88)&(q[:,3]<22))):
    r=[]
    for j in range(4):
        on=m&(np.abs(h[:,j])>.3); s=a[on,j]*np.sign(h[on,j]); r.append(f"{load.AXES[j]} {np.mean(s>.15):.0%}/{np.mean(s<-.15):.0%}")
    print(f"{name:36s} {m.mean():4.0%} of time, same/opposite: ","  ".join(r), " v3 idle %.0f %%"%(100*idle(a[m]).mean()))
e=[x for x in load.real_episodes() if x["name"]==eps[1]][0]; H,A=z[eps[1]+"/human"],z[eps[1]+"/v3"]
def vid(cam):
    with av.open(str(load.REAL/e["name"]/f"{cam}.ir.av1.mkv")) as v:
        for i,f in enumerate(v.decode(video=0)):
            if i>=3000: return
            if i>=600 and i%5==0: yield i,cv2.resize(f.to_ndarray(format="gray"),(480,360),interpolation=cv2.INTER_AREA)
out=S+"v3_on_real_drive.mp4"; W,Hh=960,600
p=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{W}x{Hh}","-r","12","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-crf","22",out],stdin=subprocess.PIPE)
F=cv2.FONT_HERSHEY_SIMPLEX; BLUE,ORANGE=(214,120,42),(52,104,235)
for (i,c),(_,r) in zip(vid("cam2"),vid("cam1")):
    im=np.full((Hh,W,3),28,np.uint8); im[:360,:480]=c[...,None]; im[:360,480:]=r[...,None]; k=min(i//5,len(H)-1)
    for t,x in (("cabin camera",10),("arm camera",490)): cv2.putText(im,t,(x,24),F,.6,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(im,f"you, {i/30:5.1f} s",(150,392),F,.6,BLUE,2,cv2.LINE_AA); cv2.putText(im,"v3, not connected to the machine",(330,392),F,.6,ORANGE,2,cv2.LINE_AA)
    for j,n in enumerate(load.AXES):
        y=420+j*44; cv2.putText(im,n,(20,y+18),F,.6,(230,230,230),1,cv2.LINE_AA); mid=540; cv2.line(im,(mid,y-4),(mid,y+30),(120,120,120),1)
        for d in (-1,1): cv2.line(im,(mid+int(d*.3*380),y-2),(mid+int(d*.3*380),y+28),(70,70,70),1)
        for x,col,o in ((H[k,j],BLUE,0),(A[k,j],ORANGE,14)): cv2.rectangle(im,(min(mid,mid+int(x*380)),y+o),(max(mid,mid+int(x*380)),y+o+11),col,-1)
    p.stdin.write(im.tobytes())
    if i==1500: cv2.imwrite(S+"v3_on_real_drive.png",im)
p.stdin.close(); p.wait()
