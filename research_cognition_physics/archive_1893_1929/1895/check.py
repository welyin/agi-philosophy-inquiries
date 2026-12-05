"""A common collision at two heights constrains the work of transporting a moving excitation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def energy(m, p):
    return np.sqrt(m*m+np.dot(p, p))


def boost(p, e, velocity):
    vv = np.dot(velocity, velocity)
    if vv == 0:
        return p.copy()
    gamma = 1/np.sqrt(1-vv)
    return p+(gamma*e+gamma**2/(1+gamma)*np.dot(velocity, p))*velocity


def basis(mass, p):
    return np.array([1, *p, energy(mass, p), *[p[i]*p[j] for i,j in zip(*np.triu_indices(3))]])


def shell_catalogue(masses, moving):
    rng = np.random.default_rng(1895)
    rows = []
    for _ in range(80):
        size = rng.uniform(0.1, 2.4)
        unit = rng.normal(size=(2, 3))
        unit /= np.linalg.norm(unit, axis=1)[:, None]
        velocity = rng.uniform(-0.4, 0.4, size=3) if moving else np.zeros(3)
        ports = []
        for direction in unit:
            ports.append([boost(sign*size*direction, np.hypot(mass, size), velocity)
                          for sign, mass in zip([1,-1], masses)])
        (p,q),(r,s) = ports
        ma, mb = masses
        assert np.allclose(p+q, r+s)
        assert abs(energy(ma,p)+energy(mb,q)-energy(ma,r)-energy(mb,s)) < 1e-12
        rows.append(np.r_[basis(ma,r)-basis(ma,p), basis(mb,s)-basis(mb,q)])
    matrix = np.asarray(rows)
    return int(np.linalg.matrix_rank(matrix, tol=1e-9))


def bisection(function, lo, hi):
    flo = function(lo)
    assert flo*function(hi)<0
    for _ in range(55):
        middle = (lo+hi)/2
        if function(middle)*flo > 0:
            lo = middle
        else:
            hi = middle
    return (lo+hi)/2


def compact(obj):
    if isinstance(obj, dict):
        return {k: compact(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [compact(x) for x in obj]
    if isinstance(obj, (float, np.floating)):
        return 0.0 if abs(obj)<1e-10 else float(f"{obj:.10g}")
    return obj


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    lapse = json.loads((HERE/cfg["lower_clock_source"]).read_bytes())["static"]["K"]
    first = json.loads((HERE/cfg["first_heat_receipt"]).read_bytes())["material_trials"]
    eligible = next(trial["either_nonzero_heat"] for trial in first
                    if trial["theta_over_pi"] == .25 and trial["model"] == "whole_carrier")
    ma, mb = cfg["rest_energies"]
    pin, qin = cfg["incoming_A_B"]
    pout, qout = cfg["outgoing_A_B"]
    kinetic_a = energy(ma,pin)-energy(ma,pout)
    kinetic_b = energy(mb,qout)-energy(mb,qin)
    assert abs(kinetic_a-kinetic_b)<1e-12 and pin+qin == pout+qout
    lower_prediction = json.loads((HERE/cfg["real_collision"]).read_bytes())
    assert np.isclose(qout, lower_prediction["untrained_asymmetric_second_outgoing_p_nominal_and_band"][0])
    assert np.isclose(kinetic_b, lower_prediction["second_kinetic_energy_nominal_and_band"][0])
    extra = cfg["upper_B_extra_energy_scale"]
    def alteration(q):
        return extra*(1-np.cos(np.pi*q/qout))
    def upper_mismatch(q):
        return lapse*(energy(ma,pin+qin-q)+energy(mb,q)-energy(ma,pin)-energy(mb,qin))+alteration(q)-alteration(qin)
    adjusted = bisection(upper_mismatch, qout-.1, qout+.1)
    assert abs(upper_mismatch(adjusted)) < 1e-13
    predicted = (lapse-1)*kinetic_a
    port_budget = 4*cfg["matched_ports_absolute_momentum_error"]*cfg["upper_energy_lipschitz_per_port"]
    total = 2*cfg["complete_energy_residual_each_height"]+port_budget+2*cfg["lift_work_readout_per_A_port"]
    assert upper_mismatch(qout)>2*total
    full, rest = [shell_catalogue([ma,mb], moving) for moving in (True,False)]
    assert full == 16 and rest < full  # Two species constants, three common momenta, one common energy.
    return compact({"finite_height_comparison": {"K_from_independent_clock": lapse,
                    "first_heat_pair_ready_fraction_prior_to_additional_scattering": eligible,
                    "energy_transferred_in_lower_collision": kinetic_a,
                    "A_lift_work_drop_and_predicted_B_gain": predicted,
                    "heldout_prediction_absolute_error_before_B_meter": total,
                    "B_lift_gain_with_extra_upper_dispersion": predicted+alteration(qout),
                    "additional_work_needed_at_same_upper_ports": upper_mismatch(qout),
                    "work_free_competitor_upper_B_momentum": adjusted,
                    "shift_against_matched_port": adjusted-qout},
                    "catalogue_in_22_coefficient_example": {"generic_rank":full,
                    "zero_total_momentum_only_rank":rest, "generic_free_coefficients":22-full}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = calculate()
    body = json.dumps(result, indent=2)+"\n"
    output = HERE/"results.json"
    if parser.parse_args().check:
        assert result == json.loads(output.read_bytes())
    else:
        output.write_text(body, encoding="utf-8")
    print("1895 primary", hashlib.sha256(body.encode()).hexdigest()[:12])
