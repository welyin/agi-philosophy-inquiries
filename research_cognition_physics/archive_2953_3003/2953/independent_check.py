"""Independent full-spectrum, local energy and information-front calculation on the 31-station rail."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("station",HERE.parent/"../archive_2915_2952/2938"/"independent_check.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
X=np.arange(-15,16)
L=len(X)
J=.1*math.exp(-2*(math.sqrt(math.cosh(.16))-1))
THERMAL=1/(math.exp(.4)+1)-1/(math.exp(3)+1)


def geometry():
    states,local=old.ordinal(0)
    local=local-np.eye(len(local))*local[0,0]
    H=np.zeros((L*L+L*(len(states)-1),)*2)
    def open_id(a,b):return a*L+b
    for a in range(L):
        for b in range(L):
            i=open_id(a,b)
            for u,v in ((a+1,b),(a,b+1)):
                if u<L and v<L:
                    k=open_id(u,v);H[i,k]=H[k,i]=-J
    positions=[]
    for a in range(L):
        offset=L*L+a*(len(local)-1)
        ids=np.r_[open_id(a,a),np.arange(offset,offset+len(local)-1)]
        H[np.ix_(ids,ids)]+=local
        positions.append(ids)
    E,U=np.linalg.eigh(H)
    return local,np.array(positions),E,U


def local_stats(wave,cut,local,ids):
    V=wave[:L*L].reshape(L,L)
    R=(X>=cut).astype(float)
    p=float((abs(V)**2*R[:,None]).sum())
    locked=wave[ids[:,1:]]
    p+=float(np.sum(abs(locked)**2*R[:,None]))
    matter=float(np.sum(R*np.einsum('ij,jk,ik->i',wave[ids].conj(),local,wave[ids]).real))
    edge=(R[:-1]+R[1:])/2
    ea=-2*J*np.sum(edge[:,None]*(V[:-1].conj()*V[1:]).real)
    eb=-2*J*np.sum(edge[None,:]*(V[:,:-1].conj()*V[:,1:]).real)
    a=int(np.where(X==cut)[0][0])
    flux=2*J*float(np.sum(np.imag(V[a-1].conj()*V[a])))
    return dict(A_present=p,closed_in_region=float(np.sum(abs(locked)**2*R[:,None])),
         motion_and_optics_right_energy=float(matter+ea+eb),closed_and_contact_energy= matter,
         A_flux=flux,hot_minus_cold_right_spin_energy=THERMAL*p,local_equal_prior_code_error=(1-p)/2)


def campaign(phi,E,U,local,ids):
    start=np.zeros(len(E),complex)
    id_b=int(np.where(X==-1)[0][0])
    i=int(np.where(X==-5)[0][0])
    start[i*L+id_b]=1/math.sqrt(2)
    start[(i+1)*L+id_b]=np.exp(1j*phi)/math.sqrt(2)
    amps=U.T@start
    def wave(t):return U@(np.exp(-1j*E*t)*amps)
    windows={}
    for t in (30,42,37):
        psi=wave(t)
        windows[str(t)]={str(cut):local_stats(psi,cut,local,ids) for cut in (2,3,4)}
        for cut in (2,3,4):
            q=windows[str(t)][str(cut)]
            h=.0001
            deriv=(local_stats(wave(t+h),cut,local,ids)["A_present"]-local_stats(wave(t-h),cut,local,ids)["A_present"])/(2*h)
            assert abs(deriv-q["A_flux"])<3e-9
            assert abs(q["A_flux"])<=2*J*math.sqrt(q["A_present"]*(1-q["A_present"]))+1e-12
    # Certify no earlier crossing using the arcsin(sqrt(p)) speed bound; certify the remaining last
    # interval with positive probability derivative and a bound on its derivative.
    r=(X>=2)
    read=np.r_[np.broadcast_to(r[:,None],(L,L)).ravel(),np.repeat(r,ids.shape[1]-1)]
    rates=E.max()-E.min()
    for rough_step in (.5,):
        grid=np.arange(0,80.001,rough_step)
        series=(U[read,:]@(amps[:,None]*np.exp(-1j*np.outer(E,grid))))
        ps=np.sum(abs(series)**2,axis=0)
    crossing=np.nonzero(ps>=.2)[0]
    if not len(crossing):
        upper=np.max((np.arcsin(np.sqrt(ps[:-1]))+np.arcsin(np.sqrt(ps[1:]))+J*np.diff(grid))/2)
        assert upper<math.asin(math.sqrt(.2))
        return dict(windows=windows,first_crossing_before_80=None,
                    certified_max_through_80=float(math.sin(upper)**2))
    k0=crossing[0];lo,hi=grid[k0-1],grid[k0]
    def prob(t):
        return float(np.linalg.norm(U[read,:]@(amps*np.exp(-1j*E*t)))**2)
    for _ in range(32):
        middle=(lo+hi)/2
        if prob(middle)>.2:hi=middle
        else:lo=middle
    first=(hi+lo)/2
    start_near=max(0.,first-1.5)
    stops=list(np.arange(0.,start_near,.15))+[start_near]
    def sampled(times):
        return np.sum(abs(U[read,:]@(amps[:,None]*np.exp(-1j*np.outer(E,times))))**2,axis=0)
    ps=sampled(stops)
    # Upper value between endpoints using a Lipschitz tent in angular arclength.
    uplim=np.max((np.arcsin(np.sqrt(ps[:-1]))+np.arcsin(np.sqrt(ps[1:]))+J*np.diff(stops))/2)
    assert uplim<math.asin(math.sqrt(.2))
    ts=np.linspace(start_near,first+.00001,301)
    all_wave=U@(amps[:,None]*np.exp(-1j*np.outer(E,ts)))
    cut=int(np.where(X==2)[0][0])
    before=all_wave[(cut-1)*L:cut*L]
    after=all_wave[cut*L:(cut+1)*L]
    fluxes=2*J*np.sum(np.imag(before.conj()*after),axis=0)
    slope_bound=float(fluxes.min()-rates*J*(ts[1]-ts[0])/2)
    assert slope_bound>0
    return dict(windows=windows,first_crossing_before_80=first,strict_local_increase_rate=slope_bound,
                certified_prior_max_prob=float(math.sin(uplim)**2))


def calculate():
    local,ids,e,u=geometry()
    return dict(hop=J,beta_population_difference=THERMAL,
                positive=campaign(math.pi/2,e,u,local,ids),negative=campaign(-math.pi/2,e,u,local,ids))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif a is None: assert b is None
    else:assert math.isclose(a,b,rel_tol=2e-9,abs_tol=4e-11),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check",action="store_true")
    g.add_argument("--write",action="store_true")
    a=p.parse_args();data=calculate(); out=HERE/"independent_results.json"
    if a.write:out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    else:
        compare(data,json.loads(out.read_bytes()))
        print("2953 independent finite rail, receiver state, cut energy, and first crossing OK")
