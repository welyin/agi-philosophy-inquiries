"""Offline check of printed MEG control and coincident radiative observables."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def opening_angle(positron_energy, photon_energy, muon_mass, electron_mass):
    # In the muon rest frame the two unobserved neutrinos have future causal sum q.
    momentum = math.sqrt(positron_energy**2 - electron_mass**2)
    missing_energy = muon_mass - positron_energy - photon_energy
    if missing_energy < 0:
        raise ValueError("Negative missing energy")
    cosine = (missing_energy**2 - momentum**2 - photon_energy**2) / (2 * momentum * photon_energy)
    if cosine < -1:
        raise ValueError("Forbidden energies")
    return math.degrees(math.acos(min(1, cosine)))


def run():
    # MEG, Eur. Phys. J. C 76 (2016) 108, Eqs. (1), (5) and Sec. 5.2.
    measured, stat, syst, leading_order = 6.03, .14, .53, 6.15
    fit_fixed, fit_free = 12.8, 11.9
    ratio = measured / leading_order
    angle = opening_angle(50, 48, 105.6584, .5110)
    assert 170 < angle < 175
    assert abs(ratio - 1) < math.hypot(stat, syst) / leading_order
    assert 0 < fit_fixed - fit_free < 1
    return {
        "data": "MEG 2009-2010, published fits, DOI 10.1140/epjc/s10052-016-3947-6",
        "positive_muons_at_rest": True,
        "cuts_MeV_Ee_Egamma_exclusive_lower": [45, 40],
        "radiative_coincidences_time_fit_and_uncertainty": [12920, 299],
        "branching_ratio_over_tree_prediction": round(ratio, 7),
        "uncertainty_on_ratio_from_measurement": round(math.hypot(stat, syst) / leading_order, 7),
        "shape_bins": 24,
        "beam_polarization_in_shape_test": -.85,
        "polarization_free_scale_fit_and_error": [-.70, .16],
        "best_scale_and_error": [.95, .04],
        "delta_profile_chi_squared_from_printed_values": round(fit_fixed - fit_free, 2),
        "chi_squared_dof_fixed_and_free_polarization": [[12.8, 23], [11.9, 22]],
        "kinematic_min_angle_deg_for_50_48_MeV": round(angle, 5),
        "same_event_energy_time_bins_in_Fermilab_recovered": False
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(run(), indent=2) + "\n").encode()
    dest = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if dest.read_bytes() != data:
            raise ValueError("Published-fit cross-check changed")
    else:
        dest.write_bytes(data)
    print("2107 MEG two-readout check", hashlib.sha256(data).hexdigest()[:12])
