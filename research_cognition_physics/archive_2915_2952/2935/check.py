"""Joint recoil triplet on the 32-unit material, in hopping, spacing and hbar units."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
COLUMNS = np.tile(np.arange(-2, 3), 3)
SIZE = len(COLUMNS)


def read(name):
    return json.loads((HERE / name).read_bytes())


def ground_hopping(vertical, bonds, sign):
    forward = np.zeros((SIZE, SIZE), dtype=complex)
    for site, m in enumerate(COLUMNS):
        if m < 2:
            value = math.sqrt(6 - m * (m + 1)) / 2
            if site // 5 == 1:
                value += 1j * sign * bonds[m + 2]
            forward[site + 1, site] = value
        if site < 10:
            forward[site + 5, site] = vertical / math.sqrt(2)
    return forward + forward.conj().T


def joint_operator(cfg, bonds, vertical, strain, chi, spin, momentum_index,
                  leakage=0.0, differential=0.0):
    spacing = cfg["site_spacing"] * (1 + strain)
    unit = 2 * math.pi / cfg["length"]
    q = unit * cfg["mode"]
    p = unit * momentum_index
    mass = cfg["support_mass"]
    # Subtract one frozen photon energy, the common photons and unshifted support energy.
    kinetic = [((p - q)**2 - p*p) / (2*mass),
               cfg["initial_g2_energy"] + ((p + q)**2 - p*p) / (2*mass),
               cfg["excitation_detuning"]]
    orbital = ground_hopping(vertical, bonds, spin)
    relay = np.diag(np.full(SIZE, kinetic[2], dtype=complex))
    for site, m in enumerate(COLUMNS):
        if m < 2:
            relay[site, site+1] = relay[site+1, site] = leakage
    legs = [np.diag(b * np.exp(1j * (chi + sign * q * spacing * COLUMNS + extra * COLUMNS)))
            for b, sign, extra in zip(cfg["leg_half_gaps"], (1, -1), (0, differential))]
    zero = np.zeros_like(orbital)
    eye = np.eye(SIZE)
    return np.block([[orbital + kinetic[0]*eye, zero, legs[0].conj().T],
                     [zero, orbital.conj() + kinetic[1]*eye, legs[1].conj().T],
                     [legs[0], legs[1], relay]])


def readouts(cfg, bonds, prior, strain, chi, p_index, leakage=0.0, differential=0.0):
    # A spin-insensitive measurement on a balanced spin initially entangled with a record.
    spectra = []
    end = np.zeros(3)
    for spin in cfg["stock_spin"]:
        h = joint_operator(cfg, bonds, prior["vertical_coupling"], strain, chi, spin, p_index,
                           leakage, differential)
        levels, states = np.linalg.eigh(h)
        spectra.extend(levels)
        # Initial g1, central site, preserved finite number/momentum sector.
        final = states @ (np.exp(-1j * prior["proper_exposure"] * levels) * states[7].conj())
        weights = np.abs(final.reshape(3, SIZE))**2 / len(cfg["stock_spin"])
        end += [weights[1].sum(), weights[1, COLUMNS == 2].sum(), weights[2].sum()]
    levels = np.array(spectra)
    free, mean = [], []
    for beta in prior["hot_cold_inverse_temperatures"]:
        w = np.exp(-beta * (levels - levels.min()))
        # Separate thermal runs prepare the canonical mixture over both registered spin sectors.
        free.append(float(levels.min() - math.log(w.sum()) / beta))
        mean.append(float(np.dot(w, levels) / w.sum()))
    return {"g2_all": end[0], "g2_right": end[1], "excited_all": end[2],
            "sector_gibbs_mean_energy": mean, "free_energy": free,
            "isochoric_heat": mean[0] - mean[1]}


def run():
    cfg = read("inputs.json")
    prior, stock, old = [read(cfg[k]) for k in ("original_clock", "original_material", "original_bonds")]
    counts = np.asarray(stock["central_counts"])
    bonds = old["source_g"] * old["rate_in_hopping_units"] * (counts[1:] + counts[:-1]) / (2 * counts.sum())
    assert counts.sum() == stock["source_total"] == 32 and np.allclose(bonds, old["forward_source_imaginary"])
    q = cfg["mode"] * 2 * math.pi / cfg["length"]
    n = cfg["photon_occupancies_at_excited"]
    p = cfg["support_momentum_index"] * 2 * math.pi / cfg["length"]
    total_p = [p-q + (n[0]+1-n[1])*q, p+q + (n[0]-n[1]-1)*q, p+(n[0]-n[1])*q]
    assert np.ptp(total_p) < 1e-12
    phases = np.asarray(cfg["phase_probe"])
    zero = np.zeros_like(phases)
    details = {}
    for name, chi, leak, delta in (("shared", zero, 0., 0.), ("unknown_common", phases, 0., 0.),
                                   ("mobile_zero", zero, cfg["excited_horizontal_leak_example"], 0.),
                                   ("mobile_unknown", phases, cfg["excited_horizontal_leak_example"], 0.),
                                   ("separate_legs", phases, 0., cfg["differential_leg_phase_radians_per_column"])):
        endpoints = [readouts(cfg, bonds, prior, e, chi, cfg["support_momentum_index"], leak, delta)
                     for e in cfg["strain_endpoints"]]
        work = np.asarray(endpoints[1]["free_energy"]) - np.asarray(endpoints[0]["free_energy"])
        details[name] = {"strain_endpoints": endpoints, "reversible_isothermal_work_on_material": work.tolist(),
                         "hot_minus_cold_work": float(work[0]-work[1])}
    base = details["shared"]
    def vals(d):
        return [v for ep in d["strain_endpoints"] for item in ep.values() for v in np.atleast_1d(item)]
    assert np.allclose(vals(base), vals(details["unknown_common"]), atol=2e-12, rtol=0)
    error = cfg["max_operator_error_per_strain_endpoint"]
    work_error = 4*error + 2*cfg["free_energy_difference_meter_error_per_isotherm"]
    shot = math.sqrt(math.log(2*cfg["simultaneous_probabilities"] / cfg["family_failure"]) /
                     (2*cfg["launches"]))
    return {"momentum_kick_per_leg": q, "relative_conversion_momentum": 2*q,
            "total_momentum_by_channel": total_p, "original_source_bonds": bonds.tolist(),
            "one_photon_couplings": [v/math.sqrt(k+1) for v,k in zip(cfg["leg_half_gaps"], n)],
            "photon_energy": cfg["light_speed"]*q,
            "rest_support_at_positive_strain": readouts(cfg,bonds,prior,cfg["strain_endpoints"][1],zero,
                                                        cfg["comparison_momentum_index"]),
            "classes": details, "hot_minus_cold_work_halfwidth": work_error,
            "joint_g2_probability_halfwidth": 2*prior["proper_exposure"]*error +
                                             cfg["all_event_io_bias_bound"] + shot}


def compare(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            compare(x[k], y[k])
    elif isinstance(x, list):
        assert len(x) == len(y)
        for a,b in zip(x,y):
            compare(a,b)
    else:
        assert math.isclose(x, y, rel_tol=1e-9, abs_tol=2e-12), (x,y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    result = run()
    if parser.parse_args().write:
        (HERE/"results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    else:
        compare(result, read("results.json"))
        print("2935 joint photon and recoil triplet, pinned relay, strain work and boundaries verified.")
