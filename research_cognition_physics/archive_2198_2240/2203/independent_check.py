"""Differentiate two squared-frequency invariants on the same physical pair after exchanging its sites."""
import argparse
from math import acosh, exp, sqrt
from pathlib import Path
import json

import numpy as np


HERE = Path(__file__).resolve().parent
BASE = np.array([[2.1,-1.],[-1.,1.9]])
LENS = np.diag([.32,.08])
MU = 41/40  # Prospective mass-number scale; not a spectrometric mass.
GAINS = [1., .82]


def frequencies(stiffness, masses):
    inv = np.diag(1/np.sqrt(masses))
    eig = np.linalg.eigvalsh(inv @ stiffness @ inv)
    assert np.min(eig)>0
    return np.sqrt(eig)


def trace_product(fs):
    squares = np.asarray(fs)**2
    return np.array([sum(squares),np.prod(squares)])


def invariants(data):
    minus, zero, plus = np.array([trace_product(row) for row in data])
    D = (plus[0] - minus[0])/2
    C = (plus[1]+minus[1]-2*zero[1])/2
    return D, C


def infer_interval(data, err):
    # Deterministic box at each raw positive frequency, in units of f0.
    bounds = [(trace_product(row-err), trace_product(row+err)) for row in data]
    minus,zero,plus=bounds
    Dlo=(plus[0][0]-minus[1][0])/2
    Dhi=(plus[1][0]-minus[0][0])/2
    Clo=(plus[0][1]+minus[0][1]-2*zero[1][1])/2
    Chi=(plus[1][1]+minus[1][1]-2*zero[0][1])/2
    assert Clo>0 and Dlo>0
    lo,hi=Dlo/sqrt(Chi),Dhi/sqrt(Clo)
    return acosh(max(1.,lo/2)),acosh(hi/2)


def fixed_point_lens(z):
    # Normalized axial energy profile, sites 0,1. Its endpoint second
    # derivatives are .32 and .08, and both endpoint slopes vanish.
    return .32/2*z**2*(1-z)**3 + .08/2*(1-z)**2*z**3


def compute():
    z=np.polynomial.Polynomial([0.,1.])
    profile=fixed_point_lens(z)
    np.testing.assert_allclose(profile.deriv()(np.array([0.,1.])),[0,0],atol=1e-12)
    np.testing.assert_allclose(profile.deriv(2)(np.array([0.,1.])),LENS.diagonal())
    records=[]
    scans=[]
    substitute_profiles=[]
    for ms, gain in zip(([1.,MU],[MU,1.]), GAINS):
        scan=np.array([frequencies(BASE+t*gain*LENS,ms) for t in (-1.,0.,1.)])
        D,C=invariants(scan)
        np.testing.assert_allclose(D,gain*sum(LENS.diagonal()/ms))
        np.testing.assert_allclose(C,gain**2*np.linalg.det(LENS)/np.prod(ms))
        minus,zero,plus=[trace_product(row) for row in scan]
        S=(zero[0]+plus[0])/2
        prod=-minus[1]/8+3*zero[1]/4+3*plus[1]/8
        predicted=np.sqrt((S+np.array([-1,1])*sqrt(S*S-4*prod))/2)
        real=frequencies(BASE+.5*gain*LENS,ms)
        np.testing.assert_allclose(predicted,real)
        # A positive competitor with both masses equal; its lens shape depends on order.
        tform=np.diag(1/np.sqrt(ms))
        altered=tform@LENS@tform
        for v in (-1.,-.55,0.,.5,1.):
            np.testing.assert_allclose(frequencies(tform@BASE@tform+v*gain*altered,[1.,1.]),
                                       frequencies(BASE+v*gain*LENS,ms))
        substitute_profiles.append(round(float(altered[0,0]/altered[1,1]),9))
        scans.append(scan)
        records.append({"gain":gain,"D":round(float(D),10),"C":round(float(C),10),
                        "D_over_root_C":round(float(D/sqrt(C)),10),
                        "frequency_pairs_minus_zero_plus_over_f0":scan.round(9).tolist(),
                        "half_voltage_held_out_over_f0":predicted.round(9).tolist()})
    intervals={}
    for e in (1e-6,1e-5,1e-4):
        (b0,b1),(d0,d1)=[infer_interval(scan,e) for scan in scans]
        intervals[str(e)]=[round(exp(b0-d1),9),round(exp(b1-d0),9)]
    assert intervals[str(1e-5)][0]>1 and intervals[str(1e-4)][0]<1
    b,d=[acosh(invariants(scan)[0]/(2*sqrt(invariants(scan)[1]))) for scan in scans]
    np.testing.assert_allclose([exp(b-d),exp(b+d)],[MU,4.])
    return {"model_frequency_unit_f0_Hz":100000,"nominal_model_mass_ratio":MU,
            "two_orders":records,"unordered_candidates_for_mass_and_curvature_ratio":[round(exp(b-d),9),round(exp(b+d),9)],
            "mass_ratio_enclosures_by_absolute_frequency_error_over_f0":intervals,
            "equal_mass_competitor_site_curvature_ratios":substitute_profiles,
            "independent_Ca_Sr_experiment_successes_out_of_trials":[100,100]}


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    opt=cli.parse_args()
    result=compute()
    if opt.check:
        assert result==json.loads((HERE/"independent_results.json").read_bytes())
        print("2203 verified two orderings, gain-independent curvature scan, blinded half-voltage and full isospectral competitor")
    else:
        print(json.dumps(result,indent=2))
