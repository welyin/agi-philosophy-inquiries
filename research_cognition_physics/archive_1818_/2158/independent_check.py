"""A finite azimuth aperture on the two-scalar J=2, m=+/-2 decay channels."""
import argparse
import cmath
import hashlib
import json
from math import pi, sin, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def sinc(x):
    return sin(x)/x if x else 1.


def aperture(center, halfwidth):
    q = 2*halfwidth/pi
    v = q*sinc(4*halfwidth)*cmath.exp(-4j*center)
    return q,v


def numerical_aperture(center, halfwidth):
    n=512
    total=0j
    for i in range(n+1):
        phi=center-halfwidth+2*halfwidth*i/n
        weight=1 if i in (0,n) else (4 if i%2 else 2)
        total += weight*cmath.exp(-4j*phi)
    return total*2*halfwidth/(3*n*pi)


def add(grams):
    return sum(q for q,v in grams),sum(v for q,v in grams)


def eigenvalues(gram):
    q,v=gram
    return [q-abs(v),q+abs(v)]


def return_stats(grams):
    # Bell on reference and source. G is a Hermitian two-by-two return Kraus.
    all_parents=sum(q*q+abs(v)**2 for q,v in grams)
    bell=sum(q*q for q,v in grams)
    return {"two_registered_parent_levels":all_parents,
            "two_levels_and_old_Bell":bell,
            "old_Bell_given_two_levels":bell/all_parents}


def rounded(obj):
    if isinstance(obj,float):
        return float(format(obj,".12g"))
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    return obj


def compute():
    single=aperture(0,pi/16)
    parts=[aperture(0,pi/32),aperture(pi/4,pi/32)]
    fused=add(parts)
    for center,half in [(0,pi/16),(0,pi/32),(pi/4,pi/32)]:
        assert abs(numerical_aperture(center,half)-aperture(center,half)[1])<5e-12
    assert abs(fused[1])<1e-16
    # Independent Bell-vector projection with Kraus G.
    def apply(gram,vec):
        q,v=gram
        a,b=vec
        return (q*a+v*b,v.conjugate()*a+q*b)
    def bell_density_check(grams):
        total=bell=0.
        for gram in grams:
            aa,ba=apply(gram,(1/sqrt(2),0.))
            ab,bb=apply(gram,(0.,1/sqrt(2)))
            total+=sum(abs(x)**2 for x in [aa,ab,ba,bb])
            bell+=abs((aa+bb)/sqrt(2))**2
        ref=return_stats(grams)
        assert abs(total-ref["two_registered_parent_levels"])<1e-15
        assert abs(bell-ref["two_levels_and_old_Bell"])<1e-15
    for grams in ([fused],parts):
        bell_density_check(grams)
    drifted=add([parts[0],aperture(pi/4+pi/180,pi/32)])
    assert abs(eigenvalues(drifted)[0]-fused[0]*(1-sinc(pi/8)*sin(pi/90)))<1e-14
    return rounded({
        "scope":"Per exclusive pair in a common radial J=2 packet; unit calibrated full-angle inverse in the listed return table.",
        "magnetic_substates":[-2,2],
        "mask_angles_on_phi_mod_pi":{"single_halfwidth":pi/16,"double_halfwidth":pi/32,
                                    "double_centers":[0.,pi/4]},
        "same_basis_acceptance_each_mask":fused[0],
        "single_opening_Gram_eigenvalues":eigenvalues(single),
        "balanced_coherent_Gram_eigenvalues":eigenvalues(fused),
        "balanced_with_one_degree_relative_misalignment_Gram_min":eigenvalues(drifted)[0],
        "best_exact_with_independent_two_particle_decoder":{
            "coherent_two_openings":eigenvalues(fused)[0],
            "irreversible_opening_record":sum(eigenvalues(g)[0] for g in parts),
            "individual_direction_fully_recorded":0},
        "bare_reciprocal_inverse_return":{
            "coherent":return_stats([fused]),"recorded":return_stats(parts),
            "absolute_error_each_for_disjoint_Bell_windows_strictly_below":fused[0]**2/4},
        "heldout_angular_test":{
            "mean_sgn_cos4phi_for_real_plus":2/pi,
            "mean_sgn_cos4phi_for_real_minus":-2/pi,
            "mean_sgn_cos4phi_for_both_magnetic_basis_states":0.}
    })


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(compute(),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=data:
            raise SystemExit("independent results differ")
    else:
        target.write_text(data,encoding="utf-8",newline="\n")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
