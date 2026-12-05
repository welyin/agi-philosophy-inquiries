"""Neutron decay: minimum unobserved photon energy for an incorrect hemisphere."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
# Rounded rest energies in keV. Their last digits do not set the precision.
MN, MP, ME = 939565.42, 938272.09, 510.999
TE = 300.0
EZ = np.array([0., 0., 1.])
EX = np.array([1., 0., 0.])


def round10(value):
    return np.round(value, 10).tolist()


def case(tp):
    pe = np.sqrt(TE*(TE + 2*ME))
    pp = np.sqrt(tp*(tp + 2*MP))
    z = MN - MP - ME - TE - tp
    difference = pp*pp - pe*pe - z*z
    sign = np.sign(difference)
    assert abs(pe-z) < pp < pe+z
    if sign > 0:
        min_photon = difference/(2*(pp-z))
    else:
        min_photon = -difference/(2*(pp+z))
    pnu = (z-min_photon)*EX
    base = pe*EZ + pnu
    photon = sign*min_photon*base/np.linalg.norm(base)
    proton = -base-photon
    assert np.isclose(np.linalg.norm(proton), pp, atol=1e-9, rtol=0)
    assert np.isclose(np.linalg.norm(photon)+np.linalg.norm(pnu), z)
    assert abs(np.dot(EZ, pnu)) < 1e-12
    return {"Tp_keV": tp, "three_body_hemisphere": int(sign),
            "min_total_unseen_photon_energy_keV": round10(min_photon),
            "tangent_neutrino_energy_keV": round10(np.linalg.norm(pnu))}


def same_visible_vectors():
    pe = np.sqrt(TE*(TE+2*ME))*EZ
    missing_p = np.array([400., 0., 70.])
    pp = -pe-missing_p
    # Rationalized proton kinetic energy to avoid subtracting rest energies.
    tp = np.dot(pp, pp)/(np.hypot(MP, np.linalg.norm(pp)) + MP)
    z = MN - MP - ME - TE - tp
    mass2 = z*z - np.dot(missing_p, missing_p)
    assert mass2 > 0
    sol = []
    for direction in (EZ, -EZ, EX):
        enu = mass2/(2*(z - np.dot(missing_p, direction)))
        photon = missing_p-enu*direction
        assert np.isclose(z-enu, np.linalg.norm(photon))
        assert np.allclose(pe+pp+enu*direction+photon, 0)
        sol.append({"nu_cos_e": int(np.dot(EZ, direction)), "nu_keV": round10(enu),
                    "photon_keV": round10(np.linalg.norm(photon))})
    minimum_wrong = ((z-400)**2+70**2)/(2*(z-400))
    assert np.isclose(sol[-1]["photon_keV"], minimum_wrong)
    return {"T_e_keV": TE, "T_p_keV": round10(tp),
            "missing_momentum_keV": missing_p.tolist(), "missing_energy_keV": round10(z),
            "missing_mass_keV": round10(np.sqrt(mass2)), "same_visible_solutions": sol,
            "min_energy_to_flip_missing_direction_hemisphere_keV": round10(minimum_wrong)}


def compute():
    pe = np.sqrt(TE*(TE+2*ME))
    w = MN - MP - ME - TE
    tp0 = (pe*pe+w*w)/(2*(MN-ME-TE))
    return {"rounded_rest_energies_keV": [MN, MP, ME],
            "examples_are_kinematic_designs": True,
            "three_body_touching_Tp_keV_at_Te_300": round10(tp0),
            "energy_only_cases": [case(t) for t in (.25, .32, .34, .40, .50)],
            "same_full_visible_event": same_visible_vectors(),
            "source_values_not_simulated_events": {
                "RDKII_photon_range_keV_approx": [14, 782],
                "RDKII_branching": [.00335, .00005, .00015],
                "aCORN_corrected_experiment_a_stat_sys": [-.10859, .00125, .00133],
                "aCORN_inferred_a0_with_u": [-.1053, .0018],
                "PERKEO_III_A0_stat_sys": [-.11985, .00017, .00012]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(compute(), indent=2)+"\n").encode()
    dest = HERE / "independent_results.json"
    if args.check:
        if dest.read_bytes() != payload:
            raise SystemExit("Stored results differ")
    else:
        with dest.open("xb") as file:
            file.write(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
