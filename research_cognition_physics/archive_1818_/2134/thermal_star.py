"""Both original mobile charges, all four levels of each star, and a physical page."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def complete_stars(mu, delta, temperature):
    omega = delta+2*mu
    coupling = sqrt(mu*(delta+mu)/3)
    h = np.zeros((4,4))
    h[:3,3] = h[3,:3] = -coupling
    h[3,3] = delta
    eigen, modes = np.linalg.eigh(h)
    assert np.allclose(eigen,[-mu,0,0,delta+mu])
    weights = np.exp(-eigen/temperature)
    weights /= weights.sum()
    thermal = (modes*weights)@modes.T
    joint = np.kron(thermal,thermal)
    both_h = np.kron(h,np.eye(4))+np.kron(np.eye(4),h)
    mid = np.array([1.,1.])/sqrt(2)
    def write_energy(phase_at_hub):
        pages = np.empty((16,2))
        for a in range(4):
            for b in range(4):
                if 3 in (a,b):
                    record = phase_at_hub*mid
                else:
                    record = [np.array([1.,0.]),np.array([0.,1.]),mid][(a-b)%3]
                pages[4*a+b] = record
        # Trace out the joint public page. The two components are its |00>, |11> amplitudes.
        following = joint*(pages@pages.T)
        return float(np.trace(both_h@(following-joint)))
    lower = 12*coupling*abs(thermal[3,0])*thermal[0,0]*(2-sqrt(2))
    assert abs(write_energy(1)-lower) < 1.e-11
    analytic_c = coupling/omega*(weights[0]-weights[-1])
    assert abs(analytic_c-thermal[3,0]) < 1.e-14
    return {"chemical_potential_or_sector_bias_imposed":False,
            "mu_delta_T":[mu,delta,temperature],
            "individual_upper_bright_probability":round(float(weights[-1]),11),
            "either_high_at_start_probability":round(float(1-(1-weights[-1])**2),11),
            "one_hub_leaf_coherence":round(float(analytic_c),11),
            "one_named_leaf_population":round(float(thermal[0,0]),11),
            "all_loaded_pair_minimum_energy_per_write_over_K":round(lower,11),
            "same_pages_opposite_invisible_hub_phase_energy":round(write_energy(-1),11),
            "measurement_duration_error_bound_over_K_for_Ktau_over_hbar_1e_minus_5":
                 round(2*omega**2*1e-5,11)}


def evaluate():
    values = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    # The supplement uses the same model parameters and original thermal scale.
    enrolled = json.loads((HERE.parent/"2124"/"inputs.json").read_text(encoding="utf8"))
    assert values["leaf_count"] == 3
    delta = values["hub_detuning_over_K"]
    mu = (sqrt(delta**2+12*values["squared_real_hopping_over_K_squared"])-delta)/2
    return complete_stars(mu,delta,enrolled["k_B_T_over_link_stiffness"])


if __name__ == "__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    checking=args.parse_args().check
    raw=json.dumps(evaluate(),indent=2)+"\n"
    out=HERE/"thermal_star_results.json"
    if checking:
        if out.read_text(encoding="utf8") != raw:
            raise ValueError("full star spectrum or physical recoil discrepancy")
    else:
        out.write_text(raw,encoding="utf8")
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
