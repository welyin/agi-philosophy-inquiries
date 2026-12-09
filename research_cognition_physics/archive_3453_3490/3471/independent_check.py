"""Two mirrored Raman clocks sharing an exact finite-number material and reference spin."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

BASE=Path(__file__).resolve().parent


def one():
    h=np.diag([0.,0.,4.,4.]).astype(complex)
    for i,j,value in ((0,2,.55),(1,2,.55),(1,3,.35)):
        h[i,j]=h[j,i]=value
    transfer=np.zeros((4,4),complex)
    transfer[3,0]=.35
    return h,transfer


def states(phi):
    h,step=one()
    bond=np.exp(1j*phi)*step
    ev,vec=np.linalg.eigh(h+bond+bond.conj().T)
    slopes=np.real(np.diag(vec.conj().T@(1j*(bond-bond.conj().T))@vec))
    return ev,vec,slopes


def run():
    s,r=20,40
    m=np.arange(-s,s+1)
    mw=m[:-1]
    weights=np.sqrt((s*(s+1)-mw*(mw+1))*(r*(r+1)-mw*(mw+1)))/(s*r)
    up=np.diag(weights,-1)
    h,step=one()
    eye=np.eye(4)
    orbital=np.kron(h,eye)+np.kron(eye,h)
    transfer=1j*np.kron(step,eye)-1j*np.kron(eye,step)
    bond=np.kron(up,transfer)
    full=np.kron(np.eye(len(m)),orbital)+bond+bond.conj().T+np.kron(np.diag(.01125*m*m),np.eye(16))
    ev,vec=np.linalg.eigh(full)
    packet=np.exp(-m*m/(4*2.**2))
    packet/=np.linalg.norm(packet)
    ep,vp,sp=states(np.pi/2)
    em,vm,sm=states(-np.pi/2)
    rows=[]
    for name,indices in (("differential",((1,0),(0,1))),("sum",((1,1),(0,0)))):
        arms=np.stack([np.kron(vp[:,i],vm[:,j]) for i,j in indices],axis=1)
        starts=np.kron(packet[:,None],arms)
        init=vec.conj().T@starts
        slopes=[sp[i]+sm[j] for i,j in indices]
        initial_rates=[]
        for j in (0,1):
            psi=starts[:,j]
            initial_rates.append(2*np.vdot(np.repeat(m,16)*psi,full@psi).imag)
        timed=[]
        for time in (2.,8.,16.):
            finals=(vec@(np.exp(-1j*ev*time)[:,None]*init)).reshape(len(m),16,2)
            selected=[finals[:,:,j]@arms[:,j].conj() for j in (0,1)]
            success=[np.vdot(v,v).real for v in selected]
            coherence=abs(np.vdot(selected[1],selected[0]))
            moment=[m@np.sum(abs(finals[:,:,j])**2,axis=1) for j in (0,1)]
            normalized=coherence/math.sqrt(math.prod(success))
            distance=math.sqrt(max(0.,1-normalized**2))
            timed.append(dict(time=time,mean_material_imbalance_m=moment,probability_of_same_clock_branches=success,
                              phase_cycled_contrast=coherence,postselected_visibility=normalized,
                              optimal_postselected_reference_trace_distance=distance))
        rows.append(dict(interferometer=name,clamped_derivatives=slopes,
                         actual_initial_dm_dt=initial_rates,timed_data=timed))
    return dict(material_spin=s,reference_spin=r,pair_role_m_plus_reference_m=0,
                hamiltonian_dimension=len(ev),sigma_m=2.,relative_kinetic_coefficient=.01125,
                original_clock_gap=ep[1]-ep[0],two_equal_clock_frequencies=abs((ep[1]-ep[0])-(em[1]-em[0]))<1e-12,
                protocols=rows)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b):compare(p,q)
    elif isinstance(a,str):assert a==b
    else:assert math.isclose(a,b,rel_tol=1e-7,abs_tol=4e-11),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3471 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.item())+"\n",encoding="utf-8")
