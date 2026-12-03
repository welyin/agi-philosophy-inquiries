"""Two measured rigidities, a moving phi, and a negative-kaon bound-state cross-check."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE=Path(__file__).resolve().parent


def cross(a,b):
    return a[0]*b[1]-a[1]*b[0]


def charges(rplus,rminus,p):
    det=cross(rplus,rminus)
    if not det:
        raise ValueError("collinear rigidities")
    return cross(p,rminus)/det,cross(rplus,p)/det


def native_recoil():
    # Illustrative perpendicular CM emission in the transverse plane and equal
    # daughter masses; inversion itself knows no kaon mass or equality of masses.
    p0,k=12.5,127.
    t=(p0,0)
    f=[(p0/2,k),(p0/2,-k)]
    for i in (0,1):
        assert charges(f[i],f[1-i],t)==(1,1)
    witness=(.9,1.06)
    rplus=[v/witness[0] for v in f[0]]
    rminus=[v/witness[1] for v in f[1]]
    assert max(abs(a-b) for a,b in zip(charges(rplus,rminus,t),witness))<1e-12
    # A known coordinatewise residual bound includes both back-extrapolations,
    # beam preparation, ISR/FSR and unobserved impulse for that candidate.
    tol=.05
    return {"nominal_P_phi_MeV":p0,"illustrative_pstar_MeV":k,
            "swapped_independent_half_momentum_discrepancy_MeV":2*k,
            "condition_number_balanced_geometry":2*k/p0,
            "sum_charge_error_over_two":tol/p0,
            "difference_charge_error_over_two":tol/(2*k),
            "each_charge_max_error":tol/p0+tol/(2*k),
            "max_relative_common_scale_pure_example":tol/p0}


def held_spectrum():
    # Manti et al. PRA 113 (2026) 022815, Table I. Same sample/shared calibration.
    calibration=(9450.23, .37,1.50,9450.28)
    observed,sstat,ssys,theory=calibration
    scalar=observed/theory
    rows={}
    for line,y,st,sy,model in [("8_to_7",6130.57,.65,1.50,6130.31),
                                ("9_to_8",4206.97,3.43,2.,4201.45)]:
        prediction=scalar*model
        # All deposited central values are allowed each quoted marginal component
        # interval; this defines a comparison rectangle, not a confidence level.
        half_width=st+sy+model/theory*(sstat+ssys)
        rows[line]={"predicted_eV":prediction,"observed_eV":y,
                    "observed_minus_prediction_eV":y-prediction,
                    "comparison_half_width_eV":half_width,
                    "residual_within_box":abs(y-prediction)<=half_width}
    return rows


def bounds():
    alpha=0.0072973525643
    # Use the mixed natural-neon original line, not its model-constrained isotope
    # splitting; bound over any contributing isotope by the largest nuclear mass.
    coefficient=10**2*alpha**2/2*(1/6**2-1/7**2)*1e6  # eV per MeV
    observed,stat,sys=9450.08,.41,1.50
    w=1025.
    pion_floor=139.
    mass_cap=20500.   # MeV; conservative nuclear-mass ceiling for natural neon
    def mu_bound(m):
        return m*mass_cap/(m+mass_cap)
    def row(m):
        mured=mu_bound(m)
        one=coefficient*mured
        return {"kaon_upper_MeV":m,"upper_reduced_mass_MeV":mured,
                "min_charge_if_correction_ceiling_50eV":math.sqrt((observed-stat-sys-50)/one),
                "minimum_upward_correction_needed_for_two_thirds_eV":observed-stat-sys-one*(2/3)**2,
                "minimum_upward_correction_needed_for_half_eV":observed-stat-sys-one/4}
    return {"Coulomb_coefficient_eV_per_MeV":coefficient,
            "no_identified_positive_daughters":row(w),
            "three_identified_pions":row(w-3*pion_floor),
            "equal_kaon_masses_extra_condition":row(w/2)}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,float):
        return round(x,10)
    return x


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    values=clean({"two_tracks":native_recoil(),"common_scale_lines":held_spectrum(),
                  "negative_charge_floor":bounds()})
    data=json.dumps(values,indent=2,allow_nan=False)+"\n"
    path=HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_bytes())!=values:
            raise SystemExit("independent calculation differs")
    else:
        path.write_text(data,encoding="utf8")
    print("1966 independent",hashlib.sha256(data.encode()).hexdigest()[:12])
