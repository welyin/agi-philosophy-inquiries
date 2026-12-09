"""Single-mass eight-orbital ring in three directions, with a tagged voltage pulse."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def kron(parts):
    out = np.array([[1.]])
    for a in parts:
        out=np.kron(out,a)
    return out


def matrices():
    one=np.eye(2)
    sx=np.array([[0,1],[1,0]])
    sy=np.array([[0,-1j],[1j,0]])
    sz=np.diag([1.,-1.])
    alpha=[]; eta=[]; zs=[]
    for i in range(3):
        alpha.append(kron([sz]*i+[sx]+[one]*(2-i)))
        eta.append(kron([sz]*i+[sy]+[one]*(2-i)))
        zs.append(kron([one]*i+[sz]+[one]*(2-i)))
    return alpha,eta,zs,kron([sz]*3)


def calc():
    cfg=read(HERE/'inputs.json')
    L,J,m=cfg['periods_per_direction'],cfg['isotropic_hopping'],cfg['dimensionless_mass']
    tau=cfg['pulse_time']
    src=read(HERE/cfg['matter'])
    assert J in src['hopping_copies'] and L==4
    alpha,eta,zs,beta=matrices()
    eye=np.eye(8)
    p0=(eye+1j*eta[1]@eta[2])/2
    kgrid=np.stack(np.meshgrid(*[np.fft.fftfreq(L)*2*np.pi]*3,indexing='ij'),axis=-1)
    H=m*beta+sum(J*(np.sin(kgrid[...,i,None,None])*alpha[i]
                    +(1-np.cos(kgrid[...,i,None,None]))*eta[i]) for i in range(3))
    phases=np.exp(-.25j*sum(kgrid[...,i,None]*np.diag(zs[i]) for i in range(3)))
    P=phases[...,None]*p0*phases.conj()[...,None,:]
    assert np.max(np.abs(H@P-P@H))<2.e-15
    assert np.max(np.abs(P@P-P))<2.e-15
    x,y,z=np.indices((L,L,L))
    phase=-np.pi/2*(y-1.5)+cfg['tag_span']*((x+4*z)/15-.5)
    minsplit=float(np.min(np.diff(np.sort(phase.flatten()))))
    assert minsplit>0
    # Columns are prepared excess pure states in the two rest-positive codeword slots.
    rest=np.linalg.eigh(p0@(eye+beta)/2)[1][:,-2:]
    ref=np.zeros((L,L,L,8,2),dtype=complex)
    ref[0,0,0]=rest
    # Add every occupied negative-band column; track its total outgoing work and collector count.
    sea=np.zeros((L,L,L,8,4*L**3),dtype=complex)
    for j,idx in enumerate(np.ndindex((L,L,L))):
        sea[idx][...,4*j:4*j+4]=np.linalg.eigh(H[idx])[1][:,:4]
    all_initial=np.concatenate([ref,sea],axis=-1)
    def pulse_v(state):
        real=np.fft.ifftn(state,axes=(0,1,2),norm='ortho')
        return np.fft.fftn(phase[...,None,None]*real,axes=(0,1,2),norm='ortho')
    # Use the Taylor expansion of the complete simultaneous H+V; no impulsive approximation.
    final=all_initial.copy()
    term=all_initial.copy()
    order=40
    for j in range(1,order+1):
        term=(-1j/j)*(tau*(H@term)+pulse_v(term))
        final+=term
    norm_bound=float(tau*np.sqrt(m*m+12*J*J)+np.max(abs(phase)))
    remainder=math.exp(norm_bound)*norm_bound**(order+1)/math.factorial(order+1)
    assert np.max(abs(np.sum(abs(final)**2,axis=(0,1,2,3))-1))<1.e-13
    def outside(state):
        return np.sum(abs((eye-P)@state)**2,axis=(0,1,2,3))
    excess=outside(final[...,:2])
    sea_count=float(np.sum(outside(final[...,2:])))
    pulse_off=-(pulse_v(final)/tau)
    pulse_on=pulse_v(all_initial)/tau
    works=np.sum((final.conj()*pulse_off+all_initial.conj()*pulse_on).real,axis=(0,1,2,3))
    dE=np.sum((final.conj()*(H@final)-all_initial.conj()*(H@all_initial)).real,axis=(0,1,2,3))
    assert np.max(abs(works-dE))<8.e-13
    delta=cfg['integrated_hamiltonian_error_bound']+cfg['collector_difference_mean_error']
    return dict(free_excess=float(np.mean(outside(ref))), free_sea_count=float(np.sum(outside(sea))),
                on_excess_individual=list(excess),on_excess_mean=float(np.mean(excess)),
                on_sea_count=sea_count,source_work_to_sea_after_pulse=float(np.sum(works[2:])),
                source_work_to_excess_mean=float(np.mean(works[:2])), pulse_source_max_abs_J=float(np.max(abs(phase))/tau),
                min_separation_voltage_J=minsplit/tau, taylor_operator_remainder=remainder,
                extra_collector_mean_band=[float(np.mean(excess))-delta,float(np.mean(excess))+delta],
                free_report_halfwidth=delta,
                independent_samples_per_branch_chebyshev_for_95pct=int(math.ceil(2*(L**3+0.25)/(.05*cfg['collector_difference_mean_error']**2))))


def match(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(match(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(match(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2.e-12,rel_tol=2.e-11)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    ans=calc()
    if args.check:
        assert match(ans,read(HERE/'results.json'))
        print('3679 free/voltage projector, sea and excess work checks passed')
    else:
        print(json.dumps(ans,indent=2,allow_nan=False))
