"""Physical density contacts and a twist-uniform finite thermalization/work bound for the hard-core ring."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIGS = list(itertools.combinations(range(4), 2))


def orbital(j, phase):
    h = np.zeros((6,6),complex)
    for col, pair in enumerate(CONFIGS):
        for old in pair:
            new = (old+1)%4
            if new in pair:
                continue
            other = next(site for site in pair if site!=old)
            row = CONFIGS.index(tuple(sorted((new,other))))
            amplitude = -j*np.exp(1j*phase/4)*(-1 if old==3 else 1)
            h[row,col] += amplitude
            h[col,row] += amplitude.conjugate()
    return h


def relaxation_example(j,phase,t):
    h = orbital(j,phase)
    e, v = np.linalg.eigh(h)
    p = np.exp(-(e-e[0])/t)
    p /= sum(p)
    eye = np.eye(6)
    # Column-wise vectorization in the energy basis. Group equal gaps, keeping coherences.
    lab = np.round(e[None,:]-e[:,None],10)
    liouv = np.zeros((36,36),complex)
    for site in range(4):
        nj = v.conj().T@np.diag([float(site in pair) for pair in CONFIGS])@v
        for gap in np.unique(lab):
            a = np.where(lab==gap,nj,0)
            rate = 1/(1+math.exp(-gap/t))
            b = a.conj().T@a
            liouv += rate*(np.kron(a.conj(),a)-.5*(np.kron(eye,b)+np.kron(b.T,eye)))
    assert np.linalg.norm(liouv@np.diag(p).reshape(-1,order="F")) < 5e-11
    ev = np.linalg.eigvals(liouv)
    decay = sorted(-ev.real)
    assert max(abs(ev.imag))<1e-8 and abs(decay[0])<1e-8 and decay[1]>1e-7
    return float(decay[1])


def summary():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    ring=json.loads((HERE/cfg["ring"]).read_bytes())
    k,r=cfg["chosen_holdout_K"],ring["reference_radius"]
    t_min=min(ring["temperatures"])
    j0=ring["reference_hopping"]
    s=math.sin(r*math.sqrt(k))/(r*math.sqrt(k))
    jmax=j0*math.exp(ring["length_elasticity"]*abs(s-1))
    area_l=2*math.pi*r*r/(1+math.sqrt(1-k*r*r))
    phi_max=abs(ring["flat_phase"])*area_l/(math.pi*r*r)
    width=4*math.sqrt(2)*jmax
    boltz=math.exp(-width/t_min)
    gap_bound=boltz**2/(33*(1+boltz))
    min_weight=boltz/6
    delta=1e-7
    count=131072
    wait=math.log(1/(2*delta*math.sqrt(min_weight)))/gap_bound
    work_bound=(jmax*phi_max)**2/(2*t_min*count)+2*delta*jmax*phi_max
    heat_bound=work_bound+2*width*delta
    adjacency=abs(orbital(1,.1))
    laplacian=np.diag(adjacency.sum(axis=1))-adjacency
    np.testing.assert_allclose(np.linalg.eigvalsh(laplacian),[0,2,2,2,4,6],atol=1e-13)
    assert heat_bound < .000042
    examples={}
    for t in ring["temperatures"]:
        samples=[relaxation_example(j0,phi+twist,t)
                 for phi in (0,phi_max/2,phi_max)
                 for twist in (0,math.pi,k*area_l/2,-k*area_l/2)]
        examples[str(t)]=[min(samples),max(samples)]
    return dict(contact_rate_unit=1, assumed_trace_distance_each_hold=delta,
        analytic_rate_lower=gap_bound, minimum_Gibbs_probability=min_weight,
        upper_sufficient_wait_in_inverse_rate_units=wait, number_of_quenches=count,
        sweep_wait_upper=(count+1)*wait, excess_work_error_each=work_bound,
        heat_error_each=heat_bound, numerically_sampled_gap_range=examples)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,abs_tol=1e-12,rel_tol=2e-7)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    grp=parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--write",action="store_true")
    grp.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=summary()
    if args.write:
        with (HERE/"thermal_contact_results.json").open("x",encoding="utf8") as f:
            json.dump(values,f,indent=2)
            f.write("\n")
    else:
        compare(values,json.loads((HERE/"thermal_contact_results.json").read_bytes()))
        print("2983 four local density contacts, ergodicity and a finite isothermal ramp verified.")
