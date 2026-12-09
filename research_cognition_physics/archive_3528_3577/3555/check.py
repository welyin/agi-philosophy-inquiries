"""Finite-range divergence exchange for two spins that move on a common cursor."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def basis():
    tensors=[np.diag([1.,-1,0])/math.sqrt(2),np.diag([-1.,-1,2])/math.sqrt(6)]
    for i,j in ((0,1),(0,2),(1,2)):
        X=np.zeros((3,3))
        X[i,j]=X[j,i]=1/math.sqrt(2)
        tensors.append(X)
    return np.array(tensors)


def tensors(k,bas):
    D=np.eye(3)
    for axis,angle in enumerate(k):
        n=np.eye(3)[axis]
        cross=np.cross(n,np.eye(3)).T
        R=np.eye(3)+math.sin(angle)*cross+(1-math.cos(angle))*(cross@cross)
        D=R@D
    b=np.array([D[2,1]-D[1,2],D[0,2]-D[2,0],D[1,0]-D[0,1]])/2
    W=np.einsum('aij,bji->ab',bas,D@bas@D.T)
    B=(bas@b).T
    assert np.max(abs(B@W-D@B))<1e-12
    return W,B,np.linalg.norm(b)


def blank_block(B,t):
    H=np.block([[np.zeros((5,5)),B.T],[B,np.zeros((3,3))]])
    vals,vec=np.linalg.eigh(H)
    unitary=(vec*np.exp(-1j*t*vals))@vec.T
    assert np.allclose(unitary@unitary.conj().T,np.eye(8))
    return unitary[:5,:5]


def compute():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    old=json.loads((HERE/cfg['upstream']).read_bytes())
    dk=2*np.pi/old['box_cells']
    g=cfg['coupling']
    bas=basis()
    k0=dk*np.asarray(cfg['calibration_mode'])
    _,_,b0=tensors(k0,bas)
    lam=np.array([1/math.sqrt(2),math.sqrt(2/3)])
    times=np.pi/(2*g*b0*lam)
    cases=[]
    for mode in old['momenta']:
        W,B,b=tensors(dk*np.asarray(mode),bas)
        ev,V=np.linalg.eigh(B.T@B)
        assert np.allclose(ev,[0,0,b*b/2,b*b/2,2*b*b/3])
        P=V[:,:2]@V[:,:2].T
        K=blank_block(g*B,times[1])@blank_block(g*B,times[0])
        mult=np.prod(np.cos(times[:,None]*g*b*lam),axis=0)
        assert np.allclose(K@P,P)
        assert np.allclose(K@W,W@K)
        assert np.allclose(V.T@K@V,np.diag(np.r_[1.,1.,mult[0],mult]))
        # The incoming material is the z-axis m=0 tensor in the real spin-2 representation.
        input_state=np.array([0.,1.,0.,0.,0.])
        weight=float(np.linalg.norm(P@input_state)**2)
        survival=float(np.linalg.norm(K@input_state)**2)
        cases.append(dict(mode=mode, b=b, TT_input_weight=weight,
                          largest_false_pass=float(max(mult**2)),
                          survival=survival, TT_after_pass=weight/survival if survival>1e-16 else None))
    scaling=[]
    for h in cfg['mode_scales']:
        _,_,b=tensors(h*k0,bas)
        tau=cfg['short_pulse_time']
        n=math.ceil(math.log(cfg['unwanted_probability_limit'])/
                    (2*math.log(abs(math.cos(tau*g*b*lam[0])))))
        scaling.append(dict(scale=h, b=b, coherent_total_time=float(sum(np.pi/(2*g*b*lam))),
                            new_blank_uses=n, short_pulses_total_time=n*tau))
    return dict(calibration_b=b0, two_pulse_durations=times.tolist(), cases=cases, scaling=scaling)


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: verify(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): verify(a,b)
    elif x is None: assert y is None
    else: assert math.isclose(x,y,abs_tol=3e-11,rel_tol=1e-8)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    path=HERE/'results.json'
    data=compute()
    if parser.parse_args().check:
        verify(data,json.loads(path.read_bytes()))
        print('3555 finite exchanges, common position and infrared time cost verified')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(data,indent=2)+'\n')
