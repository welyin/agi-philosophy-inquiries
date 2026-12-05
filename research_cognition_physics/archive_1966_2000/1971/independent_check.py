"""Shared birth reference and noisy binary erasure feedback, one finite use."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
X = np.array([[0., 1.], [1., 0.]])
H = np.array([[1., 1.], [1., -1.]]) / math.sqrt(2)
I = np.eye(2)


def check_emission_and_relay():
    old_tree = runpy.run_path(str(HERE.parent / "../archive_1930_1965/1954" / "check.py"))
    cfg = json.loads((HERE.parent / "../archive_1930_1965/1954" / "inputs.json").read_bytes())
    gate = old_tree["birth_in_sign_basis"](cfg["seed"])
    tree_columns = old_tree["actual_carriers"](gate)
    pair_words = np.kron(gate, gate).conj().T @ tree_columns
    np.testing.assert_allclose(pair_words, np.eye(4)[:, [1, 2]], atol=2e-13)
    emit = runpy.run_path(str(HERE.parent / "1970" / "check.py"))["emission"]
    # First physical member of each of the two ordered pairs is at its own station.
    for word_column, r in enumerate((1, -1)):
        idx = np.argmax(abs(pair_words[:, word_column]))
        receiver_charge = (-1) ** (idx % 2)
        assert receiver_charge == -r
        for s in (1, -1):
            photon = emit(s, r)
            for first_arm_absorber in (-receiver_charge, r):
                decoded = X @ H @ np.diag([first_arm_absorber, 1]) @ photon
                expected = -I[:, int(s == 1)]
                np.testing.assert_allclose(decoded, expected, atol=2e-13)
    return 4


def feedback(effect, crossover):
    """Equal-prior public sign success, and maximally entangled R,P return."""
    assert min(np.linalg.eigvalsh(effect)) >= -1e-12
    assert min(np.linalg.eigvalsh(I - effect)) >= -1e-12
    public = (1 + abs(effect[0, 0].real - effect[1, 1].real)) / 2
    bell_fidelity = 0.
    for ey, other in ((effect, I - effect), (I - effect, effect)):
        fy = (1 - crossover) * ey + crossover * other
        # Unnormalised block in |00>, |11>; a known diagonal phase can align it.
        block = fy.T / 2
        bell_fidelity += block.trace().real / 2 + abs(block[0, 1])
    residual = ((2*public-1)**2 + (2*abs(effect[0, 1]))**2)
    assert residual <= 1 + 1e-12
    return public, bell_fidelity


def calculate():
    columns = check_emission_and_relay()
    checks = 0
    for theta in np.linspace(0, math.pi, 31):
        axis = np.array([math.cos(theta / 2), np.exp(.63j) * math.sin(theta / 2)])
        projector = np.outer(axis, axis.conj())
        for strength in (0., .3, .75, 1.):
            effect = strength * projector + (1 - strength) * .27 * I
            for err in (0., .1, .5):
                public, fidelity = feedback(effect, err)
                cap = (1 + (1-2*err)*math.sqrt(max(0, 1-(2*public-1)**2))) / 2
                assert fidelity <= cap + 1e-12
                if strength == 1:
                    assert math.isclose(fidelity, cap, abs_tol=1e-12)
                checks += 1
    samples = {}
    for name, effect in (("unbiased_erasure", (I + X) / 2),
                         ("partial_sign", np.array([[.8, .4], [.4, .2]])),
                         ("full_sign", np.diag([1., 0.]))):
        p, f = feedback(effect, .1)
        samples[name] = {"public_guess": round(p, 12),
                         "returned_Bell_fidelity": round(f, 12)}
    return {"verified_charge_columns": columns, "finite_effect_checks": checks,
            "equal_prior_guess_without_any_shared_reference_or_message": .5,
            "neutral_output_fidelity_for_calibrated_relay": 1.,
            "feedback_crossover_probability": .1, "readouts": samples,
            "before_feedback_or_independent_fair_replacement_Bell_fidelity": .5,
            "known_message_erasure_20_percent_optimal_Bell_fidelity": .9}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    body = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Stored independent results differ")
    else:
        path.write_text(body, encoding="utf-8")
    print("1971 independent", hashlib.sha256(body.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
