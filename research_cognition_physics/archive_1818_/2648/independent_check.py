"""Recheck what resonant single-port thermal counts and a two-port holdout identify."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def rate_pair(p, pulse):
    """Initial number weights; down uses n+1, including the top represented rung."""
    n = np.arange(len(p))
    up = np.dot(p, np.sin(pulse * np.sqrt(n))**2)
    down = np.dot(p, np.sin(pulse * np.sqrt(n + 1))**2)
    return np.array([up, down])


def test_sources():
    pulse_a = math.pi / math.sqrt(2.0)
    pulse_b = math.pi / 2.0
    q = 0.5
    n = np.arange(121)
    thermal = (1.0 - q) * q**n
    sparse = np.array([2/3, 1/3])
    def ratios(p):
        return [float(r[0] / r[1]) for r in (rate_pair(p, pulse_a), rate_pair(p, pulse_b))]
    thermal_ratios = ratios(thermal)
    sparse_ratios = ratios(sparse)
    assert np.allclose(thermal_ratios, [q,q], atol=1e-13, rtol=0)
    assert abs(sparse_ratios[0] - q) < 1e-13 and q - sparse_ratios[1] > 0.1

    r = math.sqrt(38/45)
    q_low = 2**(-r)
    q_high = q
    margin_low = (1-q_low) * q_low**n
    margin_high = thermal
    product = np.outer(margin_low, margin_high)
    corr = product.copy()
    shift = min(product[0,1], product[1,0]) / 2.0
    corr[:2,:2] += shift * np.array([[1., -1.], [-1., 1.]])
    assert np.min(corr) >= 0
    for axis in (0,1):
        assert np.max(np.abs(product.sum(axis=axis) - corr.sum(axis=axis))) < 1e-14
    def entropy(p):
        return float(np.sum(-p * np.log(p)))
    mutual_information = float(np.sum(corr[:2,:2] * np.log(corr[:2,:2]/product[:2,:2])))
    entropy_drop = entropy(product) - entropy(corr)
    assert abs(entropy_drop - mutual_information) < 1e-14
    # A pair of distinct, resonant ground-state absorbers with the same calibrated pulse.
    excitation_effect = np.sin(pulse_b * np.sqrt(n))**2
    joint_product = float(excitation_effect @ product @ excitation_effect)
    joint_corr = float(excitation_effect @ corr @ excitation_effect)
    assert abs(joint_corr - joint_product - shift) < 1e-14
    return {
        "one_port": {
            "pulse_areas": [pulse_a,pulse_b],
            "thermal_up_down_ratios": thermal_ratios, "sparse_up_down_ratios": sparse_ratios,
            "heldout_ratio_difference": thermal_ratios[1] - sparse_ratios[1],
        },
        "joint_ports": {
            "Killing_energy_unit_high_mode": 1, "low_to_high_frequency": r,
            "single_mode_Gibbs_ratios": [q_low,q_high], "stationary_probability_shift": shift,
            "entropy_product_in_kB": entropy(product), "entropy_correlated_in_kB": entropy(corr),
            "exact_mutual_information_from_four_entries": mutual_information,
            "two_ground_atoms_both_excited_product": joint_product,
            "two_ground_atoms_both_excited_correlated": joint_corr,
            "absolute_holdout_difference": joint_corr - joint_product,
            "mode_probability_tail_each_at_most": float(max(q_low, q_high)**len(n)),
        },
    }


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key,item in value.items()}
    if isinstance(value, list):
        return [rounded(x) for x in value]
    if isinstance(value, (float,np.floating)):
        # Retain the magnitude of the cutoff certificate.
        return float(f"{value:.11g}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = rounded(test_sources())
    output = Path(__file__).with_name("independent_results.json")
    if args.check:
        if json.loads(output.read_bytes()) != values:
            raise ValueError("Saved thermal comparison changed")
    else:
        output.write_bytes((json.dumps(values, indent=2) + "\n").encode("utf-8"))
    signature = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12]
    print("2648 independent", signature)


if __name__ == "__main__":
    main()
