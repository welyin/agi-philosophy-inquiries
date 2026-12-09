"""Exact band multiplicity and independent basis tests of the exchange sign."""
import argparse
import itertools
import json
import math
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def calculate():
    cfg=read(HERE/"inputs.json")
    dev=read(HERE/cfg["device"])
    cargo=read(HERE/cfg["source"])
    gates=read(HERE/cfg["gates"])
    tau=cargo["common_population_lifetime_s"]
    f=dev["f0_Hz"]*math.sqrt(32/3)
    rate=gates["link_frequency_Hz"]
    hits=[]
    vals=(0,1,3,4,3,1)
    for q in itertools.product(range(6),repeat=3):
        v=[vals[j] for j in q]
        s=sum(v)
        if not s: continue
        h=[1+Fr(j,12) for j in v]
        tr=sum(t*(s-u) for t,u in zip(h,v))
        det=s*sum(v[i]*h[(i+1)%3]*h[(i+2)%3] for i in range(3))
        target=Fr(32,3)
        if target**2-tr*target+det==0:
            assert 2*target!=tr
            hits.append(list(q))
    assert len(hits)==3
    rows=[]
    for k in cfg["label_counts"]:
        basis=list(itertools.permutations(range(k)))
        sign=np.array([(-1)**sum(u>v for i,u in enumerate(p) for v in p[i+1:]) for p in basis])
        bare=sign/math.sqrt(len(basis))
        phase=np.where([p[0]==0 and p[1]==1 for p in basis],-1,1)
        angle=math.pi/2 if k==2 else 2*math.pi/3
        mode=np.eye(k)*np.exp(-1j*angle) + np.ones((k,k))*(1-np.exp(-1j*angle))/k
        np.testing.assert_allclose(abs(mode)**2,1/k)
        # Project tensor-product propagator to readouts with all rails distinct.
        coincidence=np.array([[np.prod(mode[list(a),list(b)]) for b in basis] for a in basis])
        singular=np.linalg.svd(coincidence,compute_uv=False)
        gap=1-singular[1]
        assert gap>0
        np.testing.assert_allclose(coincidence@bare,np.linalg.det(mode)*bare)
        success=math.exp(-k*cfg["measurement_window_s"]/tau)
        trace_err=cfg["contamination_per_heralded_input_upper"]
        # Each analyzer runs on exactly one photon per tag; other sectors are excluded by number readout.
        tol=cfg["read_probability_halfwidth_per_herald"]
        gate_err=k*cfg["single_particle_analysis_operator_norm_error"]
        f_lower=(2*success-2*tol-gate_err-(1+singular[1])*(success+tol))/gap
        rows_here=[]
        for label,psi in (("antisymmetric",bare),("two_occupancy_phase",phase*bare)):
            p=np.linalg.norm(coincidence@psi)**2
            rows_here.append({"input":label,"ideal_rotated_all_distinct":p,
                              "unconditional_rotated_all_distinct_per_herald":success*p,
                              "singlet_or_two_rail_minus_overlap":abs(bare@psi)**2})
        separation=rows_here[0]["unconditional_rotated_all_distinct_per_herald"]-rows_here[1]["unconditional_rotated_all_distinct_per_herald"]
        assert separation>2*(tol+gate_err+trace_err)
        throughput=[]
        for temp in dev["temperatures_K"]:
            z=math.exp(-dev["Planck_Js"]*f/(dev["Boltzmann_J_per_K"]*temp))
            all_empty=(1-z)**(3*k)
            hsrc=all_empty*math.exp(-k*cfg["preparation_s"]/tau)/math.factorial(k)
            throughput.append({"temperature_K":temp,"all_banks_empty":all_empty,
                               "herald_per_raw_if_sources_loaded":hsrc,
                               "surviving_singlet_read_per_raw_if_sources_loaded":hsrc*success})
        rows.append({"tags":k,"preparation_probability_given_no_loss":1/math.factorial(k),
                     "mixer_single_pass_s":angle/(2*math.pi*rate*k),
                     "projector_overlap_singular_values":np.round(singular,12).tolist(),
                     "surviving_one_per_tag_per_herald":success,
                     "independent_state_overlap_lower_per_herald_at_nominal_counts":f_lower,
                     "state_overlap_lower_among_one_per_tag_at_nominal_counts":f_lower/(success+tol),
                     "distinct_read_of_dephased_mixture":np.trace(coincidence.conj().T@coincidence).real/len(basis),
                     "rows":rows_here,"raw_throughput":throughput})
    # Wedge^2(U) = det(U) U* in the oriented complement basis. Use a general complex unitary.
    angles=np.diag(np.exp(1j*np.array([.31,.47,-.78])))
    V=np.exp(2j*np.pi*np.outer(range(3),range(3))/3)/math.sqrt(3)
    U=V@angles@V.conj().T
    wedge=np.array([[np.linalg.det(U[np.ix_([(i+1)%3,(i+2)%3],[(j+1)%3,(j+2)%3])])
                     for j in range(3)] for i in range(3)])
    np.testing.assert_allclose(wedge,np.linalg.det(U)*U.conj(),atol=1e-14)
    return {"original_equal_frequency_modes":hits,
            "unlabeled_Fock_irrep_dimensions_2_3":[math.comb(4,2),math.comb(5,3)],"rows":rows}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b): check(u,v)
    elif isinstance(a,str):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,atol=1e-14,rtol=1e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=calculate()
    if args.check:
        check(result,read(HERE/"results.json"))
        print("3703 same-frequency labels, wedge and determinant tests and thermal budgets verified")
    else:
        print(json.dumps(result,indent=2))
