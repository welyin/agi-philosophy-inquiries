"""Two-body return spectra and joint readings driven by the archived lineage."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def run():
    mass, incident, momentum = 3., math.sqrt(2), 1.
    energy = mass + incident
    rest_mass = math.sqrt(energy**2 - momentum**2)
    speed, gamma = momentum/energy, energy/rest_mass
    line = (rest_mass**2 - mass**2)/(2*rest_mass)
    bins = {}
    for name, limits in (("low", (-1., -.96)), ("high", (.96, 1.))):
        spectrum = []
        for cosine in limits:
            # Boost one genuine massless ray out of the parent's rest frame.
            photon_energy = gamma*line*(1 + speed*cosine)
            parallel = gamma*line*(cosine + speed)
            transverse = line*math.sqrt(1-cosine**2)
            assert abs(parallel**2 + transverse**2 - photon_energy**2) < 1e-13
            assert abs((energy-photon_energy)**2 - (momentum-parallel)**2 - transverse**2 - mass**2) < 1e-13
            lab_cosine = parallel/photon_energy
            predicted = rest_mass*line / (energy-momentum*lab_cosine)
            assert abs(predicted-photon_energy) < 2e-15
            spectrum.append(photon_energy)
        bins[name] = spectrum
    high, low = bins["high"][1], bins["low"][0]
    assert abs((high-low)/(high+low) - speed) < 1e-15
    assert bins["high"][0] - bins["low"][1] > 2*.01
    lineage = runpy.run_path(str(HERE.parent / "1824/check.py"))
    _, gates = lineage["original"]()
    records = {}
    for setting in ("shared", "fresh"):
        law = np.zeros((2, 2))
        for a, b in itertools.product(range(2), repeat=2):
            product = gates[b] @ gates[a]
            effect = product.conj().T @ product
            np.testing.assert_allclose(effect, np.eye(2)/4, rtol=0, atol=3e-15)
            law[a, a if setting == "shared" else b] += effect[0, 0].real
        np.testing.assert_allclose(law.sum(axis=0), [.5, .5], atol=3e-15, rtol=0)
        np.testing.assert_allclose(law.sum(axis=1), [.5, .5], atol=3e-15, rtol=0)
        positive = law[law>0]
        entropy = -positive @ np.log(positive)
        records[setting] = {"frequency_bins": law.round(12).tolist(),
                            "unequal_bin_probability": round(float(law[1, 0]+law[0, 1]), 12),
                            "joint_entropy_nats": round(float(entropy), 12)}
    old_rows = json.loads((HERE.parent / "1838/results.json").read_bytes())["rows"]
    source_rate = 4/9
    for sign in (-1, 0, 1):
        assert abs(source_rate-old_rows[f"t2_lambda{sign}"]["residual_KG_energy_over_gap"]) < 1e-10
    double_hit = ((1-.96)/2)**2
    delta_entropy = records["fresh"]["joint_entropy_nats"]-records["shared"]["joint_entropy_nats"]
    assert abs(delta_entropy-math.log(2)) < 1e-12
    return {"parent_rest_mass": round(rest_mass, 12), "recoil_speed": round(speed, 12),
            "rest_frame_return_line": round(line, 12), "lab_bins": {k: np.round(v,12).tolist() for k,v in bins.items()},
            "per_line_energy_error_contract": .01, "records_given_two_hits": records,
            "double_hit_given_two_successful_returns": round(double_hit, 12),
            "double_hit_per_source_trial_ideal_unit_capture_and_return": round(source_rate*double_hit, 12),
            "joint_free_energy_difference_in_source_gaps_at_old_temperature": round(math.log(2)/math.log(5/2), 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = run()
    path = HERE / "independent_results.json"
    if args.check:
        assert output == json.loads(path.read_bytes())
        print("1845 independent", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
