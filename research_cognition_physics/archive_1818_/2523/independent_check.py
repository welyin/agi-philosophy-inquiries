"""Two equal temporal bins drawn from one calibrated cavity after pump shutoff."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def rounded(value):
    return round(float(value),10)


def fock_check(n):
    # Real normalized two-bin coefficients and the uncollected late remainder.
    weights=(1/3,1/3,1/3)
    psi={}
    for early in range(n+1):
        for late in range(n-early+1):
            tail=n-early-late
            norm=math.comb(n,early)*math.comb(n-early,late)
            psi[early,late,tail]=math.sqrt(norm*math.prod(w**k for w,k in zip(weights,(early,late,tail))))
    assert abs(sum(v*v for v in psi.values())-1)<1e-13
    dark={}
    cross=0.
    for (early,late,tail),value in psi.items():
        cross+=early*late*value**2
        if early:
            key=(early-1,late,tail)
            dark[key]=dark.get(key,0.)+math.sqrt(early/2)*value
        if late:
            key=(early,late-1,tail)
            dark[key]=dark.get(key,0.)-math.sqrt(late/2)*value
    assert max(map(abs,dark.values()),default=0)<1e-13
    assert abs(cross-n*(n-1)/9)<1e-12


def predict(kappa, occupation):
    p=1/3
    single=1/(1+occupation*p)
    common=1/(1+occupation*2*p)
    independent=single**2
    gap=common-independent
    return {
        "inferred_initial_population_under_balanced_flux":rounded(occupation),
        "end_early_ns": rounded(1e9*math.log(1.5)/kappa),
        "end_late_ns": rounded(1e9*math.log(3)/kappa),
        "each_window_thermal_mean_if_thermal":rounded(occupation*p),
        "independent_dark_click_if_thermal":rounded(1-single),
        "common_dark_click_if_ideal":0.,
        "common_joint_no_click_if_thermal":rounded(common),
        "independent_joint_no_click_if_thermal":rounded(independent),
        "joint_vacuum_difference":rounded(gap),
    }


def calculate():
    for n in range(19):
        fock_check(n)
    kappa=np.array([5.26e8,4.51e8])
    numer=2*math.pi*np.array([5.092e9,6.955e9])/np.array([60.8,97.0])
    assert max(abs(numer/kappa-1))<.002
    cases={}
    for n in (.10,.2,.4,.7,1.,1.5):
        na,nb=n*np.sqrt(kappa[::-1]/kappa)
        assert np.isclose(na*kappa[0],nb*kappa[1])
        cases[str(n)]={"a":predict(kappa[0],na),"b":predict(kappa[1],nb)}
    # 90 percent overlap with an independent path phase error of 12 degrees.
    imperfect=(1-.9*math.cos(math.radians(12)))/2
    return {"round":2523,"source_DOI":"10.1103/PhysRevX.11.031008",
            "source_loaded_energy_decay_per_s":kappa.tolist(),
            "source_effective_acquisition_bandwidth_MHz":525,
            "conditional_b_dark_click_using_printed_450M_flux_instead_of_n1p5":
                predict(kappa[1],450e6/kappa[1])["independent_dark_click_if_thermal"],
            "counterfactual_shutoff_and_mode_sorter":cases,
            "dark_power_fraction_overlap_point9_phase_12deg":rounded(imperfect),
            "largest_Fock_number_matrix_element_crosscheck":18}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    data=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check:
        if json.loads(data)!=json.loads(dest.read_bytes()):
            raise SystemExit("2523 independent results mismatch")
    else:
        dest.write_bytes(data)
    print("2523 independent",hashlib.sha256(data).hexdigest()[:12])
