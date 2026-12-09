"""Finite x-chain orbitals, physical Peierls pulse and oriented read."""
import os
for opt in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[opt]="1"
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=json.loads((HERE.parent/"../archive_3387_3421/3417"/"results.json").read_text(encoding="utf8"))[-1]["root"]
C,S=np.cos(ROOT["angle"]),np.sin(ROOT["angle"])
M=ROOT["masses"]


def f(k):
    return 2*(C*np.sin(k)-S*np.sin(3*k))


def vertex(k):
    return 2*(C*np.cos(k)-3*S*np.cos(3*k)),2*(-C*np.sin(k)+9*S*np.sin(3*k))


def spatial(shape,v,amp,q,read_sine):
    r=np.indices(shape).reshape(3,-1).T
    n=math.prod(shape)
    h=np.zeros((n,n),complex)
    j=np.zeros_like(h)
    cos=np.cos(q*r[:,0]); sin=np.sin(q*r[:,0])
    for ax in range(3):
        eta=(-1.)**r[:,:ax].sum(axis=1)
        for step,t in ((1,C),(3,-S),(2,v/4)):
            if step==2 and ax!=0: continue
            end=r.copy()
            end[:,ax]=(r[:,ax]+step)%shape[ax]
            ids=np.ravel_multi_index(end.T,shape)
            phase=np.exp(1j*step*amp*cos) if ax==1 else 1.
            hop=-1j*t*eta*phase
            h[np.arange(n),ids]+=hop
            if ax==1:
                j[np.arange(n),ids]+=hop*1j*step*(sin if read_sine else cos)
    return h+h.conj().T,j+j.conj().T,(-1.)**r.sum(axis=1)


def exact_pulse(shape,v,amp,on,after):
    q=2*np.pi/shape[0]
    h0,js,parity=spatial(shape,v,0.,q,True)
    _,jc,_=spatial(shape,v,0.,q,False)
    h1,_,_=spatial(shape,v,amp,q,True)
    n=math.prod(shape)
    results=np.zeros(4)
    for m in M:
        for sign in (1,-1):
            site=np.diag(sign*m*parity)
            e0,b0=np.linalg.eigh(h0+site)
            e1,b1=np.linalg.eigh(h1+site)
            u0=b0[:,e0<0]
            u=b1@(np.exp(-1j*e1*on)[:,None]*(b1.conj().T@u0))
            pre=b0.conj().T@u
            final=b0@(np.exp(-1j*e0*after)[:,None]*pre)
            dens=final@final.conj().T-u0@u0.conj().T
            results+=np.array([np.trace(js@dens).real,np.trace(jc@dens).real,
                               np.sum(e0[:,None]*abs(pre)**2)-e0[e0<0].sum(),
                               np.sum(abs(pre[e0>0])**2)])/n
    return dict(zip(("sin_current","cos_current","cycle_work","pairs"),results.tolist()))


def spectrum(shape,v,mode):
    nx,ny,nz=shape
    q=2*np.pi*mode/nx
    tr=np.roll(np.eye(nx),1,axis=1)
    two=tr@tr
    three=two@tr
    # The reversible i**x rephasing makes the old x transfer real, and flips sin(2k).
    dx=C*(tr+tr.T)+S*(three+three.T)+1j*v*(two-two.T)/4
    ix=np.eye(2)
    sx=np.array([[0.,1.],[1.,0.]])
    sz=np.diag([1.,-1.])
    parity=np.diag((-1.)**np.arange(nx))
    base=np.kron(dx,ix)
    ymat=np.kron(parity,sx)
    phase=np.repeat(np.exp(1j*q*np.arange(nx)),2)
    ds=[]; plus=[]; minus=[]; contact=0.
    scale=4/(nx*ny*nz)
    for m in M:
        for ky in 2*np.pi*np.arange(ny//2)/ny:
            vy,cy=vertex(ky)
            for kz in 2*np.pi*np.arange(nz//2)/nz:
                h=base+np.kron(parity,f(ky)*sx+np.sqrt(m*m+f(kz)**2)*sz)
                e,b=np.linalg.eigh(h)
                low,high=b[:,e<0],b[:,e>0]
                assert low.shape[1]==nx
                ds.append((e[e>0,None]-e[None,e<0]).ravel())
                y=ymat@low
                contact+=(low.conj()*y).sum().real*cy*scale
                for vec,sink in ((phase,plus),(phase.conj(),minus)):
                    elem=high.conj().T@(vec[:,None]*y)
                    sink.append(scale*vy**2*np.abs(elem.ravel())**2)
    d=np.concatenate(ds)
    p=np.concatenate(plus)
    n=np.concatenate(minus)
    for_out={}
    for sign,pos,neg in ((1,p,n),(-1,n,p)):
        active=(pos>1.e-15)
        threshold=float(np.min(d[active]))
        def k(z):
            return contact+np.sum(pos/(z-d)-neg/(z+d))
        lo=0.;hi=min(threshold*.99, .82)
        assert k(lo)>0>k(hi)
        for _ in range(42):
            mid=(lo+hi)/2
            if k(mid)>0: lo=mid
            else: hi=mid
        z=.31+.01j
        for_out[str(sign)]={"zero":(lo+hi)/2,"first_active_gap":threshold,
                            "K_at_0.31_plus_.01i":[k(z).real,k(z).imag]}
    return {"shape":shape,"v":v,"mode":mode,"q":q,"contact":contact,"directions":for_out,
            "drift_from_zeros":(for_out["1"]["zero"]-for_out["-1"]["zero"])/(2*q)}


def run():
    large=spectrum((32,32,12),.5,1)
    pulses=[]
    for v,amp in ((.5,.06),(-.5,.06),(0.,.06),(.5,.03)):
        output=exact_pulse((8,4,4),v,amp,.7,1.3)
        assert output["cycle_work"]>0 and output["pairs"]>0
        pulses.append({"velocity":v,"amplitude":amp,**output})
    assert abs(pulses[0]["sin_current"]+pulses[1]["sin_current"])<1.e-12
    assert abs(pulses[2]["sin_current"])<1.e-12
    return {"larger_finite_directional_spectrum":large,"physical_pulse_shape":[8,4,4],
            "duration":.7,"read_after_switch_off":1.3,"finite_amplitude_results":pulses}


def agree(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: agree(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b): agree(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1.e-7,abs_tol=1.e-11),(a,b)


if __name__=="__main__":
    data=run()
    path=HERE/"independent_results.json"
    if "--check" in sys.argv:
        agree(data,json.loads(path.read_text(encoding="utf8")))
        print("3428 finite real-link propagation, opposite q and signed pulse verified.")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
