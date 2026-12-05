# Unknown motion: baseline dp(t) free at every epoch (no encoder/IMU), oscillator phase free per epoch,
# integers resolved. Far-field emitters with unknown directions; gauge: emitter-1 direction fixed (frame rotation).
import numpy as np
lam=3e8/915e6; kc=2*np.pi/lam; T=10.0; N=120; t=np.linspace(0,T,N); sig=np.deg2rad(2.0)
def true_dp(a):
    return np.c_[1.0+a*np.cos(2*np.pi*t/T)-a, a*np.sin(2*np.pi*t/T)]   # actual relative motion (unknown to estimator)
def run(angles, a=0.25, known_motion=False):
    K=len(angles); dp0=true_dp(a)
    def unpack(x):
        i=0; th=x[i:i+N]; i+=N
        if known_motion: dp=dp0+x[i:i+2]; i+=2      # only initial baseline unknown
        else: dp=x[i:i+2*N].reshape(N,2); i+=2*N
        ang=np.r_[angles[0], x[i:i+K-1]]            # emitter-1 direction fixed = rotation gauge
        return th,dp,ang
    def model(x):
        th,dp,ang=unpack(x); U=np.c_[np.sin(ang),np.cos(ang)]
        return np.concatenate([th + kc*(dp@U[k]) for k in range(K)])
    x0=np.r_[np.zeros(N), (np.zeros(2) if known_motion else dp0.ravel()), angles[1:]]
    J=np.zeros((K*N,len(x0)))
    for j in range(len(x0)):
        h=1e-7; xp,xm=x0.copy(),x0.copy(); xp[j]+=h; xm[j]-=h
        J[:,j]=(model(xp)-model(xm))/(2*h)
    F=J.T@J/sig**2; s=np.linalg.svd(F,compute_uv=False); cond=s[0]/s[-1]
    if cond>1e13: return None
    C=np.linalg.inv(F)
    # transfer: target 60 deg from emitter-1 direction, at final epoch
    ut=np.array([np.sin(angles[0]+np.deg2rad(60)),np.cos(angles[0]+np.deg2rad(60))]); u1=np.array([np.sin(angles[0]),np.cos(angles[0])])
    g=np.zeros(len(x0))
    if known_motion: g[N:N+2]=kc*(ut-u1)
    else: g[N+2*(N-1):N+2*N]=kc*(ut-u1)
    return np.rad2deg(np.sqrt(g@C@g))
def show(lbl,*a,**k):
    r=run(*a,**k); print(f"{lbl:55s} " + ("NOT IDENTIFIABLE" if r is None else f"transfer sd {r:6.2f} deg"))
A3=[0.3,-0.9,1.6]; A4=[0.3,-0.9,1.6,-2.4]; A5=[0.3,-0.9,1.6,-2.4,2.6]
print("integers resolved, 2 deg/epoch, 120 epochs, 915 MHz")
show("3 emitters, KNOWN motion (encoder)",A3,known_motion=True)
show("3 emitters, UNKNOWN motion",A3)
show("4 emitters, UNKNOWN motion",A4)
show("5 emitters, UNKNOWN motion",A5)
for a in [0.0,0.02,0.05,0.25]:
    show(f"4 emitters, UNKNOWN motion, arc radius {a} m",A4,a=a)
