"""Axial modes, electrical visibility, and an external two-ion geometry/spectral holdout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def ca_material(middle_mass):
    charges = np.array([1.,2.,1.])
    masses = np.array([1.,middle_mass,1.])
    extent = (charges[1]+.25)**(1/3)
    x = np.array([-extent,0.,extent])
    h = np.diag(charges)
    for i in range(3):
        for j in range(i):
            diff = np.eye(3)[i]-np.eye(3)[j]
            h += 2*charges[i]*charges[j]*np.outer(diff,diff)/abs(x[i]-x[j])**3
    values, basis = np.linalg.eigh(h/np.sqrt(np.outer(masses,masses)))
    q = charges/np.sqrt(masses)
    projections = abs(basis.T@q)/np.linalg.norm(q)
    eps = .01
    secure_low = (np.maximum(0,projections-eps)/(1+eps))**2
    secure_high = np.minimum(1.,((projections+eps)/(1-eps))**2)
    assert abs(values[1]-3)<1e-13
    return {"frequencies_over_Ca_single":np.sqrt(values).tolist(),
            "line_spectrum_kHz_at_119":(119*np.sqrt(values)).tolist(),
            "electric_weight_fraction":(projections**2).tolist(),
            "high_mode_kinetic_fraction_at_both_visible_sites":float(sum(basis[[0,2],-1]**2)),
            "high_mode_weight_field_error_1pct":[secure_low[-1],secure_high[-1]],
            "length_over_three_single":extent/1.25**(1/3)}


def yb_spectrum(eta,mu=1.):
    mass = np.array([1.,mu])
    k2 = mu*eta**2
    h = np.diag([1.,k2])+2*k2/(1+k2)*np.array([[1.,-1.],[-1.,1.]])
    squared = np.linalg.eigvalsh(h/np.sqrt(np.outer(mass,mass)))
    assert abs(np.prod(squared)-3*eta**2)<2e-12
    return np.sqrt(squared)


def invert(target,mode):
    lo,hi=1.,5.
    for _ in range(60):
        mid=(lo+hi)/2
        if yb_spectrum(mid)[mode] < target:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def bright_ratio(eta,q):
    return (4*q/(1+eta**(-2))**2)**(1/3)


def compute():
    single,lo,hi=474.,670.,1250.
    observed_x,dx = 1.74,.04
    eta = invert(lo/single,0)
    eta_lo = invert((lo-.5)/(single+.5),0)
    eta_hi = invert((lo+.5)/(single-.5),0)
    pos_signals = [bright_ratio(eta,1),bright_ratio(eta,2)]
    q_low = (observed_x-dx)**3*(1+eta_hi**-2)**2/4
    q_high = (observed_x+dx)**3*(1+eta_lo**-2)**2/4
    # Determinant of the axial Hessian gives a relation independent of relative mass.
    mass_free_eta = lo*hi/(np.sqrt(3)*single**2)
    t = mass_free_eta**2
    coeff = ((lo/single)**2+(hi/single)**2-1-t)/(2*t)
    mu_unconstrained = (1-coeff)/(coeff*t-1)
    free_q = observed_x**3*(1+1/(mu_unconstrained*t))**2/4
    calcium = ca_material(1)
    doubled_mass=ca_material(2)
    assert calcium["high_mode_weight_field_error_1pct"][0] > .14
    assert doubled_mass["high_mode_weight_field_error_1pct"][1] < .00011
    return {"calcium":{"known_equal_isotope_mass":calcium,
            "same_positions_dark_double_mass_comparator":doubled_mass,
            "same_device_approximate_low_ratio_in_thesis":1.15,
            "max_abs_frequency_fraction_electron_mass_correction":
                1/math.sqrt(1-.000549/39.9)-1},
            "external_yb":{"printed_single_common_breath_kHz":[single,lo,hi],
            "printed_bright_position_ratio":[observed_x,dx],
            "pure_rf_prediction":(single*yb_spectrum(2)).tolist(),
            "eta_from_low_only":eta,"eta_from_high_only_for_audit":invert(hi/single,1),
            "predicted_high_kHz":single*yb_spectrum(eta)[1],
            "predicted_minus_printed_high_kHz":single*yb_spectrum(eta)[1]-hi,
            "conditional_eta_rounding_box": [eta_lo,eta_hi],
            "conditional_high_rounding_box":[(single-.5)*yb_spectrum(eta_lo)[1],
                                            (single+.5)*yb_spectrum(eta_hi)[1]],
            "predicted_bright_positions_if_charges_one_two":pos_signals,
            "charge_lower_without_any_dark_mass_or_stiffness":(observed_x-dx)**3/4,
            "singly_charged_max_bright_shift_ratio":4**(1/3),
            "minimum_bright_stiffness_drop_to_mimic_single_charge":1-4/(observed_x-dx)**3,
            "inferred_dark_charge_with_low_and_image":observed_x**3*(1+eta**-2)**2/4,
            "inferred_charge_box_including_assumed_rounding":[q_low,q_high],
            "both_mixed_lines_used_no_frequency_holdout":{
                "inferred_single_dark_over_bright_frequency":mass_free_eta,
                "inferred_dark_over_bright_mass":mu_unconstrained,
                "inferred_dark_charge_with_image":free_q}}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-10,atol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    path=Path(__file__).with_name("independent_results.json")
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("3038 axial calcium and independent Yb position/frequency checks OK")
