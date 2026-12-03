"""Independent Z2 twirls on two field species, one reference or two preparations."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


I = np.eye(2)
X = np.array([[0, 1], [1, 0.]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])


def product(*operators):
    out = np.array([[1.]])
    for operator in operators:
        out = np.kron(out, operator)
    return out


def twirl(delta, group_generators):
    out = delta.copy()
    for generator in group_generators:
        out = (out + generator @ out @ generator) / 2
    return out


def norm(value):
    return float(np.sum(np.abs(np.linalg.eigvalsh(value))))


def binary_information(correlation):
    return sum((1 + s * correlation) / 2 * math.log1p(s * correlation) for s in (-1, 1))


def compute():
    # Finite noncommuting test states check only the algebra calculation.
    rho_a = [(I + 0.41 * Z + sign * (0.53 * X + 0.21 * Y)) / 2 for sign in (1, -1)]
    rho_b = [(I - 0.27 * Z + sign * (0.46 * X - 0.31 * Y)) / 2 for sign in (1, -1)]
    assert min(np.min(np.linalg.eigvalsh(r)) for r in rho_a + rho_b) > 0
    da, db = (rho_a[0] - rho_a[1]) / 2, (rho_b[0] - rho_b[1]) / 2
    shared = sum(product(a, b) for a, b in zip(rho_a, rho_b)) / 2
    independent = sum(product(a, b) for a, b in itertools.product(rho_a, rho_b)) / 4
    diff = shared - independent
    unconstrained = norm(diff) / 2
    np.testing.assert_allclose(diff, product(da, db), atol=1e-14)
    assert norm(twirl(diff, [product(Z, I), product(I, Z)])) < 1e-12
    refs = []
    for p, coherence in ((0.9, 0.3), (0.5, 0.5), (0.5, 0.0)):
        reference = np.zeros((4, 4), complex)
        reference[1, 1], reference[2, 2] = p, 1 - p
        reference[1, 2] = coherence * np.exp(0.37j)
        reference[2, 1] = np.conj(reference[1, 2])
        generator_a, generator_b = product(Z, I, Z, I), product(I, Z, I, Z)
        operational = norm(twirl(product(diff, reference), [generator_a, generator_b])) / 2
        assert abs(operational - 2 * coherence * unconstrained) < 1e-12
        refs.append({"p01": p, "abs_c": coherence, "operational_TV": round(operational, 10)})
    two_difference = product(shared, shared) - product(independent, independent)
    two = twirl(two_difference, [product(Z, I, Z, I), product(I, Z, I, Z)])
    np.testing.assert_allclose(two, product(da, db, da, db), atol=1e-14)
    assert abs(norm(two) / 2 - (norm(da) * norm(db))**2 / 2) < 1e-12
    assert norm(twirl(two_difference, [product(*(Z if site == j else I for site in range(4)))
                                      for j in range(4)])) < 1e-12
    examples = []
    for name, visibility in (("primary_Ramsey", math.exp(-0.5) * math.sin(1)),
                             ("Gaussian_quadrant_unit_snr", math.erf(1 / math.sqrt(2)))):
        r = visibility**2
        eta = 0.6
        examples.append({"readout": name, "local_conditional_visibility": round(visibility, 10),
                         "single_Ramsey_or_quadrant_with_reference_same_sign":
                         round((1 + eta * r) / 2, 10),
                         "single_classical_KL_nats": round(binary_information(eta * r), 10),
                         "two_trials_no_reference_even_product_plus": round((1 + r**2) / 2, 10),
                         "two_trial_KL_lower_nats": round(binary_information(r**2), 10),
                         "covariance_two_trials_reusing_one_eta_0p6_token":
                         round(r**2 * (1 - eta**2), 10)})
    return {"round": 2450, "distances_are_half_norm": True,
            "finite_identity_check_not_wedge_spectrum":
            {"unconstrained_TV": round(unconstrained, 10), "single_reference": refs,
             "two_fresh_trials_one_local_convention_each_TV": round(norm(two) / 2, 10),
             "fresh_sign_convention_each_species_each_trial_TV": 0.0},
            "accessible_readout_designs_not_QFT_entropy_measurements": examples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = (json.dumps(compute(), indent=2) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if check or path.exists():
        assert result == path.read_bytes()
    else:
        with path.open("xb") as stream:
            stream.write(result)
    print("2450 independent", hashlib.sha256(result).hexdigest()[:12])
