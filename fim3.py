# Model with realistic oscillator phase noise: relative oscillator phase theta(t) is a free unknown per epoch.
# Single-difference (node2 - node1) carrier phase for emitter k at epoch n:
#   SD_k[n] = theta[n] + A_k - kc * g_k[n] + noise,  A_k = per-emitter constant (integer ambiguity etc.)
#   near field: g_k = |pE_k - (p20 + d2)| - |pE_k - d1| ; far field: g_k = -u_k . (p20 + d2 - d1)
import numpy as np
c=3e8; f=915e6; lam=c/f; kc=2*np.pi/lam
T=10.0; N=200; t=np.linspace(0,T,N); sig=np.deg2rad(2.0)
p20=np.array([1.0,0.0]); u_t=np.array([np.sin(np.deg2rad(60)),np.cos(np.deg2rad(60))])
def circ(a,ph): return a*np.c_[np.cos(2*np.pi*t/T+ph)-np.cos(ph), np.sin(2*np.pi*t/T+ph)-np.sin(ph)]
def paths(kind,a=0.5):
    z=np.zeros((N,2))
    if kind=='static': return z,z
    if kind=='line_same': d=np.c_[2*t/T,0*t]; return d,d
    if kind=='line_n2': return z,np.c_[2*t/T,0*t]
    if kind=='circles': return circ(a,0),circ(a,np.pi/2)
def run(emit, kind, ambig_known=False, a=0.5):
    d1,d2=paths(kind,a); K=len(emit)
    # params: theta[N], A_2..A_K (A_1 merged into theta), p20(2), per-emitter geometry (near: 2, far: 1 angle)
    def unpack(x):
        th=x[:N]; i=N
        A=np.zeros(K)
        if not ambig_known: A[1:]=x[i:i+K-1]; i+=K-1
        q=x[i:i+2]; i+=2; geo=[]
        for kd,e in emit:
            if kd=='near': geo.append(x[i:i+2]); i+=2
            else: geo.append(x[i:i+1]); i+=1
        return th,A,q,geo
    def model(x):
        th,A,q,geo=unpack(x); out=[]
        for k,((kd,e),gk) in enumerate(zip(emit,geo)):
            if kd=='near':
                g=np.linalg.norm(gk-(q+d2),axis=1)-np.linalg.norm(gk-d1,axis=1)
            else:
                u=np.array([np.sin(gk[0]),np.cos(gk[0])]); g=-((q+d2-d1)@u)
            out.append(th+A[k]-kc*g)
        return np.concatenate(out)
    x0=[0.0]*N+([] if ambig_known else [0.5]*(K-1))+list(p20)
    for kd,e in emit: x0+= list(e) if kd=='near' else [e]
    x0=np.array(x0,float)
    J=np.zeros((K*N,len(x0)))
    for j in range(len(x0)):
        h=1e-6*max(1,abs(x0[j])); xp,xm=x0.copy(),x0.copy(); xp[j]+=h; xm[j]-=h
        J[:,j]=(model(xp)-model(xm))/(2*h)
    F=J.T@J/sig**2
    qi=N+(0 if ambig_known else K-1)
    s=np.linalg.svd(F,compute_uv=False); cond=s[0]/s[-1]
    if cond>1e13: return None
    C=np.linalg.inv(F); Cq=C[qi:qi+2,qi:qi+2]
    # transfer to far target relative to emitter-1 reference direction (theta tracked by emitter 1)
    kd,e=emit[0]
    if kd=='far': u1=np.array([np.sin(e),np.cos(e)])
    else: v=np.array(e)-(p20+d2[-1]); u1=v/np.linalg.norm(v)
    gvec=kc*(u_t-u1)
    return np.sqrt(np.diag(Cq))*1e3, np.rad2deg(np.sqrt(gvec@Cq@gvec))
def show(lbl,*a,**k):
    r=run(*a,**k)
    if r is None: print(f"{lbl:62s} baseline NOT IDENTIFIABLE")
    else: print(f"{lbl:62s} baseline sd {r[0][0]:7.2f}/{r[0][1]:7.2f} mm  transfer sd {r[1]:7.2f} deg")
near1=('near',(2.0,5.0)); near2=('near',(-3.0,4.0)); near3=('near',(4.0,-3.0))
far=[('far',0.3),('far',-0.9),('far',1.6),('far',-2.4)]
print("sigma=2 deg per epoch per emitter, 200 epochs over 10 s, 915 MHz; oscillator phase free each epoch")
print("-- float ambiguities (integers NOT resolved)")
for kind in ['static','line_same','line_n2','circles']:
    show(f"  1 near emitter, {kind}",[near1],kind)
for kind in ['static','circles']:
    show(f"  2 near emitters, {kind}",[near1,near2],kind)
    show(f"  3 near emitters, {kind}",[near1,near2,near3],kind)
    show(f"  3 far emitters, {kind}",far[:3],kind)
print("-- integer ambiguities resolved (A_k known)")
for kind in ['static','line_same','circles']:
    show(f"  1 near emitter, {kind}",[near1],kind,ambig_known=True)
    show(f"  2 far emitters, {kind}",far[:2],kind,ambig_known=True)
    show(f"  3 far emitters, {kind}",far[:3],kind,ambig_known=True)
    show(f"  3 near emitters, {kind}",[near1,near2,near3],kind,ambig_known=True)
print("-- motion amplitude sweep, 3 far emitters, integers resolved")
for a in [0.02,0.05,0.1,0.25,0.5]:
    show(f"  circles radius {a} m",far[:3],'circles',ambig_known=True,a=a)
