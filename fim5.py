# V3 figure data. Same model as fim4.py: far-field emitters, per-epoch free oscillator phase,
# integers resolved, rotation gauge fixed by emitter-1 direction, 915 MHz, 2 deg/epoch, 120 epochs over 10 s.
import numpy as np, json
lam=3e8/915e6; kc=2*np.pi/lam; T=10.0; N=120; t=np.linspace(0,T,N); sig=np.deg2rad(2.0)
def true_dp(a):
    return np.c_[1.0+a*np.cos(2*np.pi*t/T)-a, a*np.sin(2*np.pi*t/T)]
def run(angles, a=0.25, mode="unknown"):
    K=len(angles); dp0=true_dp(a)
    def unpack(x):
        i=0; th=x[i:i+N]; i+=N
        if mode=="unknown": dp=x[i:i+2*N].reshape(N,2); i+=2*N
        else: dp=dp0+x[i:i+2]; i+=2
        ang=np.r_[angles[0], x[i:i+K-1]]
        return th,dp,ang
    def model(x):
        th,dp,ang=unpack(x); U=np.c_[np.sin(ang),np.cos(ang)]
        return np.concatenate([th + kc*(dp@U[k]) for k in range(K)])
    x0=np.r_[np.zeros(N), (dp0.ravel() if mode=="unknown" else np.zeros(2)), angles[1:]]
    J=np.zeros((K*N,len(x0)))
    for j in range(len(x0)):
        h=1e-7; xp,xm=x0.copy(),x0.copy(); xp[j]+=h; xm[j]-=h
        J[:,j]=(model(xp)-model(xm))/(2*h)
    F=J.T@J/sig**2; s=np.linalg.svd(F,compute_uv=False)
    if s[0]/s[-1]>1e13: return None
    C=np.linalg.inv(F)
    ut=np.array([np.sin(angles[0]+np.deg2rad(60)),np.cos(angles[0]+np.deg2rad(60))]); u1=np.array([np.sin(angles[0]),np.cos(angles[0])])
    g=np.zeros(len(x0))
    if mode=="unknown": g[N+2*(N-1):N+2*N]=kc*(ut-u1)
    else: g[N:N+2]=kc*(ut-u1)
    return float(np.rad2deg(np.sqrt(g@C@g)))
ANG=[0.3,-0.9,1.6,-2.4,2.6,-0.2,1.0]
out={}
# 1) identifiability map
grid=[]
for mode,a in [("static",0.0),("known",0.25),("unknown",0.25)]:
    for K in range(1,8):
        r=run(ANG[:K],a=a,mode=("known" if mode=="static" else mode))
        grid.append({"motion":mode,"emitters":K,"sd_deg":None if r is None else round(r,2)})
        print(mode,K,r)
out["grid"]=grid
# 2) amplitude sweep
amp=[]
for a in [0.02,0.05,0.10,0.25,0.50]:
    rk=run(ANG[:3],a=a,mode="known"); ru=run(ANG[:5],a=a,mode="unknown")
    amp.append({"radius_cm":round(a*100),"known_3":None if rk is None else round(rk,2),"unknown_5":None if ru is None else round(ru,2)})
    print("amp",a,rk,ru)
out["amp"]=amp
# 3) CDOP vs angular spread (5 emitters, unknown motion), emitters evenly spread over the sector, target at sector centre+
cd=[]
for spread in [30,60,90,120,180,240,300,330]:
    base=np.deg2rad(np.linspace(-spread/2,spread/2,5))+0.3
    r=run(list(base),a=0.25,mode="unknown")
    cd.append({"spread_deg":spread,"cdop":None if r is None else round(r/2.0,2)})
    print("spread",spread,r)
out["cdop"]=cd
json.dump(out,open("/home/claude/sim/fim5_out.json","w"),indent=1)
