"""Two-site canonical two-species Bose-Hubbard array with number-resolved Rabi spectroscopy."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

BASE=Path(__file__).resolve().parent


def bond(n):
    k=np.arange(n)
    vals=-np.sqrt((k+1)*(n-k))
    return np.diag(vals,1)+np.diag(vals,-1)


def sector(n1,n2,u,cross):
    l1,l2=np.ix_(np.arange(n1+1),np.arange(n2+1))
    r1,r2=n1-l1,n2-l2
    onsite=u*(l1*(l1-1)+l2*(l2-1)+r1*(r1-1)+r2*(r2-1))/2+cross*(l1*l2+r1*r2)
    return np.kron(bond(n1),np.eye(n2+1))+np.kron(np.eye(n1+1),bond(n2))+np.diag(onsite.ravel())


def run():
    per_species=40
    u,cross=.01875,.01125
    h0=sector(per_species,per_species,u,cross)
    eo,vo=np.linalg.eigh(h0)
    gs=vo[:,0].reshape(41,41)
    h1=sector(41,39,u,cross)
    e,v=np.linalg.eigh(h1)
    omega=e-eo[0]
    i,j=np.ix_(np.arange(41),np.arange(1,41))
    target=np.zeros((42,40))
    target[1:,:]+=np.sqrt((i+1)*j)*gs[:,1:]/2
    i,j=np.ix_(np.arange(41),np.arange(40))
    target[:-1,:]-=np.sqrt((41-i)*(40-j))*gs[:,:-1]/2
    weight=abs(v.T@target.ravel())**2
    active=weight>1e-13*weight.sum()
    assert np.all(omega>0)
    m1=sum(weight*omega)
    ket=target.ravel()
    direct=ket@h1@ket-eo[0]*(ket@ket)
    assert abs(m1-direct)<1e-9
    stat=2*np.sum(weight/omega)
    timed=[dict(time=t,AA_step=2*np.sum(weight*(1-np.cos(omega*t))/omega),
                raw_relative_density_step=0.) for t in (.2,.5,1.,2.,4.)]
    idx=np.flatnonzero(active)
    lines=[dict(frequency=omega[k],weight_in_one_adjacent_number_sector=weight[k]) for k in idx[:5]]
    return dict(sites=2,atoms=80,initial_N1_N2=[40,40],hopping=1.,U=u,U12=cross,
                initial_sector_dimension=len(eo),adjacent_sector_dimension=len(e),
                energy=eo[0],minimum_number_change_gap=omega[0],
                summed_Rabi_weight_per_site=np.sum(weight),first_bright_weight_fraction=weight[idx[0]]/weight.sum(),
                first_moment_per_site=m1,static_AA_per_site=stat,times=timed,lines=lines)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b):compare(p,q)
    else:assert math.isclose(a,b,rel_tol=5e-8,abs_tol=5e-10),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3470 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
