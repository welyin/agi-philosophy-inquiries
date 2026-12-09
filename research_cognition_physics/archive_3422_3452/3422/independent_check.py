"""Exact real-space clock switch, finite filled lattice, and signed work ledger."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
ROOT=json.loads((HERE.parent/"../archive_3387_3421/3417"/"results.json").read_text(encoding="utf-8"))[-1]["root"]
ANGLE=ROOT["angle"]
MASSES=ROOT["masses"]


def one_block(H,C,amp,gate,T):
    n=len(C)
    e0,v=np.linalg.eigh(H)
    neg=e0<0
    U=v[:,neg]
    N=1+amp*C
    clock=np.sqrt(N)
    H1=(clock[:,None]*H*clock[None,:] if gate=="geometric" else H*(N[:,None]+N[None,:])/2)
    e1,v1=np.linalg.eigh(H1)
    assert sum(e1<0)==sum(neg)
    rotating=v1.T@U
    evolved=v1@(np.exp(-1j*e1*T)[:,None]*rotating)
    measured=np.abs(v.T@evolved)**2
    transfers=measured[~neg].sum()
    bare=e0[neg].sum()
    sudden=np.sum(e1[:,None]*np.abs(rotating)**2)-bare
    cyclic=np.sum(e0[~neg,None]*measured[~neg]) + np.sum((-e0[neg])*(1-measured[neg].sum(axis=1)))
    # Independent nonnegative spectral formula for this real symmetric reciprocal pulse.
    gap=e0[~neg,None]-e0[None,neg]
    cycle_positive=np.sum(gap*measured[~neg])
    assert abs(cyclic-cycle_positive) < 1e-11
    V=(C[:,None]+C[None,:])*H/2
    Vpn=v[:,~neg].T@V@U
    common_p=np.sum(4*np.abs(Vpn)**2*np.sin(gap*T/2)**2/gap)
    arithmetic_static=-np.sum(np.abs(Vpn)**2/gap)
    return np.array([e1[e1<0].sum()-bare,sudden,cycle_positive-sudden,cycle_positive,
                     transfers,common_p,arithmetic_static])/n


def experiment(shape,mode,amp,T):
    nx,ny,nz=shape
    kx=2*np.pi*mode/nx
    profile=np.cos(kx*np.arange(nx))
    for size in shape: assert size%4==0
    step=np.roll(np.eye(nx),1,axis=1)
    third=np.roll(np.eye(nx),3,axis=1)
    space=np.cos(ANGLE)*(step+step.T)+np.sin(ANGLE)*(third+third.T)
    parity=np.diag((-1.)**np.arange(nx))
    def f(k): return 2*(np.cos(ANGLE)*np.sin(k)-np.sin(ANGLE)*np.sin(3*k))
    momenta=[2*np.pi*np.arange(n//2)/n for n in [ny,nz]]
    rows={}
    for name,m in zip(("heavy","light"),MASSES):
        totals={key:np.zeros(7) for key in ("geometric","arithmetic")}
        for ky in momenta[0]:
            for kz in momenta[1]:
                transverse=np.sqrt(m*m+f(ky)**2+f(kz)**2)
                for sign in (-1,1):
                    H=space+sign*transverse*parity
                    for gate in totals:
                        totals[gate]+=one_block(H,profile,amp,gate,T)
        keys=("adiabatic_insertion","sudden_on","sudden_off","cycle_work",
              "cycle_pairs","cycle_work_leading_over_amplitude_squared","arithmetic_static_leading_over_amplitude_squared")
        rows[name]={gate:dict(zip(keys,(arr/(ny*nz/4)).tolist())) for gate,arr in totals.items()}
    total={gate:{key:sum(rows[tag][gate][key] for tag in rows) for key in rows["heavy"][gate]}
           for gate in ("geometric","arithmetic")}
    assert total["geometric"]["adiabatic_insertion"]>0>total["arithmetic"]["adiabatic_insertion"]
    if mode%2 and nx%(2*mode)==0:
        assert np.max(abs(np.roll(profile,nx//(2*mode))+profile))<1e-12
    return {"shape":shape,"mode":mode,"q":kx,"amplitude":amp,"hold_time":T,"total_per_site":total,"by_mass_per_site":rows}


def run():
    shape=[24,12,12]
    rows=[experiment(shape,mode,amp,1.25) for mode,amp in ((1,.025),(1,.4),(3,.025),(3,.4),(3,.7))]
    for row in rows:
        tot=row["total_per_site"]
        assert abs(tot["arithmetic"]["sudden_on"])<1e-12
        assert tot["geometric"]["cycle_work"]>0 and tot["arithmetic"]["cycle_work"]>0
        assert abs(tot["geometric"]["cycle_work_leading_over_amplitude_squared"]-
                   tot["arithmetic"]["cycle_work_leading_over_amplitude_squared"])<1e-14
    small_shape=[4,4,4]
    reduced=experiment(small_shape,1,.4,1.25)["total_per_site"]
    coordinates=list(itertools.product(range(4),repeat=3))
    index={r:i for i,r in enumerate(coordinates)}
    space=np.zeros((64,64))
    for i,r in enumerate(coordinates):
        for axis in range(3):
            sign=(-1)**sum(r[:axis])
            for step,amplitude in ((1,np.cos(ANGLE)),(3,np.sin(ANGLE))):
                target=list(r)
                target[axis]=(target[axis]+step)%4
                j=index[tuple(target)]
                space[i,j]+=sign*amplitude
                space[j,i]+=sign*amplitude
    internal=(MASSES[0]-MASSES[1])*(np.diag(np.ones(3),1)+np.diag(np.ones(3),-1))
    H=np.kron(space,np.eye(4))+np.kron(np.diag([(-1)**sum(r) for r in coordinates]),internal)
    C=np.repeat([math.cos(np.pi*r[0]/2) for r in coordinates],4)
    full={}
    for gate in reduced:
        row=4*one_block(H,C,.4,gate,1.25)
        full[gate]=dict(zip(reduced[gate].keys(),row.tolist()))
        assert max(abs(full[gate][key]-reduced[gate][key]) for key in reduced[gate])<1e-12
    return {"theta":ANGLE,"masses_heavy_light":MASSES,"finite_pulses":rows,
            "whole_256_orbital_realspace_crosscheck":full}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=5e-8,abs_tol=3e-12),(a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    out=run()
    target=HERE/"independent_results.json"
    if opt.check:
        compare(out,json.loads(target.read_text(encoding="utf-8")))
        print("3422 independent --check passed")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
