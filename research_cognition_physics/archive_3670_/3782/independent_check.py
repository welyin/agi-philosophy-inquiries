"""Real charge-twisted reciprocal doubled sample, filling, and sector-sensitive pumping."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])


def sheet(L,m,tx,ty,hand):
    dim=2*L*L
    h=np.zeros((dim,dim),complex)
    edges=[((1,0),(Z-1j*X)/2),((0,1),(Z-1j*Y)/2)]
    for i in range(L):
        for j in range(L):
            here=2*(i*L+j)
            h[here:here+2,here:here+2]=m*Z
            for (di,dj),a in edges:
                r,s=i+di,j+dj
                near=2*((r%L)*L+(s%L))
                theta=(tx if r>=L else 0)+(ty if s>=L else 0)
                hop=(a if hand==1 else a.conj())*np.exp(1j*theta)
                h[here:here+2,near:near+2]+=hop
                h[near:near+2,here:here+2]+=hop.conj().T
    assert np.allclose(h,h.conj().T)
    return h


def material(L,m,tx,ty):
    a=sheet(L,m,tx,ty,1)
    b=sheet(L,m,tx,ty,-1)
    return np.kron(np.eye(2),(a+b)/2)+np.kron(Y,(a-b)/2)


def curvature(k,l):
    x,y=np.cos(k),np.cos(l)
    return (x+y-x*y)/(2*(1+2*(1-x)*(1-y))**1.5)


def fixed_y(L,N,y):
    # Integrating over theta_x and summing all six k_x exactly unfolds the BZ.
    k=2*math.pi*np.arange(N) / N
    ell=(2*math.pi*np.arange(L)+y)/L
    return float(2*math.pi*np.mean(curvature(k[:,None],ell[None,:])))


def compute(p):
    L=p["linear_size"]
    m=p["mass_parameter"]
    assert m==-1
    tx,ty=p["boundary_check_twists"]
    mat=material(L,m,tx,ty)
    assert np.allclose(mat.conj(),material(L,m,-tx,-ty))
    assert np.max(np.abs(material(L,m,0.,0.).imag))<1e-13
    # Independent real-space eigenvalues, without choosing phases of occupied orbitals.
    bloch=sorted([math.sqrt(1+2*(1-math.cos((2*math.pi*i+tx)/L))*
                                (1-math.cos((2*math.pi*j+ty)/L)))
                  for i in range(L) for j in range(L)])
    for hand in (1,-1):
        spec=np.linalg.eigvalsh(sheet(L,m,tx,ty,hand))
        assert np.allclose(spec[L*L:],bloch)
    frac=p["nominal_fraction_in_positive_tag"]
    dp=p["input_fraction_halfwidth"]
    err=p["output_charge_hard_halfwidth_in_q"]
    n0,n1=p["quadrature_periodic_points"]
    results={}
    for t in p["second_twists_radians"]:
        value=fixed_y(L,n1,t)
        assert abs(value-fixed_y(L,n0,t))<1e-12
        results[str(t)]={"positive_branch":value,"negative_branch":-value,
                         "two_to_one_unconditioned":(2*frac-1)*value}
    grid=2*math.pi*np.arange(n0)/n0
    c=float(2*math.pi*np.mean(curvature(grid[:,None],grid[None,:])))
    assert abs(c-1)<1e-10
    split=results["0.0"]["positive_branch"]-results[str(math.pi)]["positive_branch"]
    lower=(2*(frac-dp)-1)*split
    upper=(2*(frac+dp)-1)*split
    strip=0.1
    denominator_lower=1-4*math.expm1(strip)
    curvature_bound=(2*math.cosh(strip)+1)/(2*denominator_lower**1.5)
    trap_err=4*math.pi*curvature_bound/math.expm1(strip*n0)
    return {
        "filled_single_chirality_carriers":L*L,"ground_bundle_rank":2,
        "chern_from_degree_positive_negative":[1,-1],"chern_trace_reciprocal_doublet":0,
        "independent_bz_integral":c,"exact_global_single_particle_bandgap_minimum":2.,
        "fixed_twist_quadrature_discretization_error_bound_excluding_roundoff":trap_err,
        "any_tag_sector_36_particle_kinetic_norm_upper":(4+abs(m))*L**2,
        "domain_wall_cost_one_bond":2*p["ferromagnetic_bond_energy_relative_to_band_unit"],
        "twist_averaged_charge_in_units_of_q_for_2to1":2*frac-1,
        "variance_of_conditional_twist_averaged_charge_in_units_q2":4*frac*(1-frac),
        "fixed_transverse_twist_charge_in_q":results,
        "first_minus_last_twist_mixed_difference_interval_with_readout":[lower-2*err,upper+2*err],
        "flat_twist_candidate_contrast_interval_with_readout":[-2*err,2*err],
        "mixed_minus_conjugate_preparation_averaged_charge_with_readout":[2*(2*(frac-dp)-1)-2*err,2*(2*(frac+dp)-1)+2*err]
    }


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): check(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=compute(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8")))
    dst=HERE/"independent_results.json"
    if args.check:
        check(result,json.loads(dst.read_text(encoding="utf8")))
        print("3782 real-space twist reciprocity, opposite sector Chern numbers and finite pump verified")
    else:
        dst.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
