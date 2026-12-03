"""Connect the actual R1821 energy port to the original R1237 decorated carrier."""

import argparse
import hashlib
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_bytes())
ATOL = 2e-10


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=ATOL, rtol=0)


def h(probability):
    return -sum(v*math.log(v) for v in (probability, 1-probability) if v > 0)


def digits(value):
    return round(float(value), 12)


def check_carrier():
    geometry = runpy.run_path(str(HERE / SPEC["carrier_program"]))
    table, insertion, permutations, _ = geometry["carrier"]()
    assert table["area_eigenvalues"] == [4, 6] and len(permutations) == 720
    e = float(F(SPEC["common_energy_units"]["boundary_e"]))
    g = float(F(SPEC["common_energy_units"]["boundary_g"]))
    gap = float(SPEC["common_energy_units"]["upstream_gap"])
    assert gap == 2*e and 4*e > np.sqrt(2)*g
    # Original ordering is 7 boundary values by 2 work occupancies.
    incoming0 = np.eye(14)[:, [0, 2]]
    incoming1 = np.eye(14)[:, [1, 3]]
    incoming = np.column_stack((incoming0, incoming1))
    target = np.zeros((14, 2), complex)
    target[4::2] = insertion
    change = incoming1 - target
    u1 = np.eye(14) - change @ change.conj().T
    equal(u1 @ incoming0, incoming0)
    equal(u1 @ incoming1, target)
    energy = np.diag(np.repeat(np.array([4, 4, 6, 6, 6, 6, 6])*e, 2) +
                     np.tile([0, gap], 7))
    equal(u1 @ energy, energy @ u1)
    blocks = []
    tstar = np.pi/(np.sqrt(2)*g)
    for index, perm in enumerate(permutations):
        geom = np.eye(7, dtype=complex)
        geom[2:, 2:] = perm
        u2 = np.kron(geom, np.eye(2))
        endpoint = u2 @ u1 @ incoming
        equal(endpoint[1::2], 0)
        blocks.append(endpoint[::2])
        if index in (0, 19, 719):
            joint = np.kron(np.eye(3), energy)
            joint = joint.astype(complex)
            joint[14:28, :14] = g*u1
            joint[28:42, 14:28] = g*u2
            joint[:14, 14:28] = g*u1.conj().T
            joint[14:28, 28:42] = g*u2.conj().T
            vals, vecs = np.linalg.eigh(joint)
            source = np.zeros((42, 4))
            source[:14] = incoming
            evolved = vecs @ (np.exp(-1j*tstar*vals)[:, None]*(vecs.conj().T@source))
            equal(evolved[:28], 0)
            equal(evolved[28:], -endpoint * np.exp(-1j*tstar*np.array([4*e,4*e,6*e,6*e])))
    blocks = np.stack(blocks)
    # All four input directions and their off-diagonal matrix units. Summing
    # the physical flags gives the boundary channel with all partners allowed.
    for i in range(4):
        for j in range(4):
            actual = blocks[:, :, i].T @ blocks[:, :, j].conj() / len(blocks)
            expected = np.zeros((7, 7))
            if i < 2 and j < 2:
                expected[i,j] = 1
            if i == j and i >= 2:
                expected[2:,2:] = np.eye(5)/5
            equal(actual, expected)
    return table["kinematic_dimension"]


def calculate():
    dimension = check_carrier()
    material = runpy.run_path(str(HERE / SPEC["material_source_program"]))
    sourcetable = json.loads((HERE / SPEC["registered_source_results"]).read_bytes())
    original_ref = json.loads((HERE / SPEC["thermal_reference"]).read_bytes())
    assert original_ref and material["run"]() == sourcetable
    pulse, evolve, n_b = material["pulse"], material["evolve"], material["N_B"]
    p = F(SPEC["primary_thermal_probability"])
    rows = {}
    for r in (0, 1):
        rho = np.kron(np.diag([1-r,r]), np.diag([1-float(p),float(p)]))
        prep = [evolve(pulse(a), rho) for a in (math.pi/4,3*math.pi/4)]
        direct = (p+r)/2
        read = [F(r), p]
        equal([material["tr"](h0, n_b) for h0 in prep], float(direct))
        equal([material["tr"](evolve(pulse(math.pi/4),h0), n_b) for h0 in prep],
              list(map(float,read)))
        rows[str(r)] = {
            "direct_activation_probability_and_gain_in_quanta": str(direct),
            "labelled_heat_increment_per_gap_above_unused_bath": str(direct-p),
            "direct_fraction_of_success_from_newly_excited_B":
                str(F(r)*(1-p)/2/direct),
            "after_analysis_activation_probabilities": list(map(str,read)),
            "additional_analysis_transfer_per_gap": [str(v-direct) for v in read],
            "direct_mean_area_in_a": str(4+2*direct),
            "after_analysis_mean_area_in_a": [str(4+2*v) for v in read],
            "after_R1820_geometry_minimum_area_probability_difference":
                sourcetable["branches"][str(r)]["guaranteed_B_probability_separation_after_geometry"],
        }
    beta = math.log(5/2)  # inverse temperature times the common gap
    old_gibbs = original_ref["full_Gibbs_checks"][1]
    equal(2 * old_gibbs["beta"], beta)  # source numeric units had e=1.
    equal(old_gibbs["boundary_diagonal"], [1/4]*2 + [1/10]*5)
    matched_p = F(SPEC["shared_temperature_probability"])
    equal(math.exp(beta), float((1-matched_p)/matched_p))
    r = SPEC["fixed_public_branch_for_local_reference"]
    x0 = (F(1,2)-matched_p)/(r-matched_p)
    mirror = (1-2*matched_p)/(r-matched_p)
    delta = F(SPEC["linear_response_offset"])
    def entropy(b):
        return math.log(2) + float(b)*beta + h(float(b))
    equal(entropy(1-matched_p)-entropy(matched_p),
          float(1-2*matched_p)*beta)
    deficit = float(delta)*beta - (entropy(F(1,2)+delta)-entropy(F(1,2)))
    equal(deficit, math.log(2)-h(float(F(1,2)+delta)))
    lower = 2*float(delta)**2
    upper = lower/(1-4*float(delta)**2)
    assert lower <= deficit <= upper
    return {
        "verified_kinematic_dimension": dimension,
        "physical_work_and_geometry_input_matrix_units": 16,
        "full_permutation_flags": 720,
        "both_work_occupancies_checked_on_original_Hamiltonian": True,
        "areas_and_energy_bookkeeping": rows,
        "temperature_and_marginal_matching": {
            "bath_p": str(matched_p), "effective_reference_six_leg_chance": "1/2",
            "r1_exchange_probability_for_local_equilibrium": str(x0),
            "r1_exchange_probability_for_finite_mirror": str(mirror),
            "dS_dQ_at_zero_exchange_in_units_of_reference_beta": 2,
            "dS_dQ_at_matched_marginal_in_units_of_reference_beta": 1,
            "positive_entropy_deficit_for_delta_b_0p01": digits(deficit),
            "quadratic_bracket": [digits(lower), digits(upper)]
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    payload = (json.dumps(result, indent=2, ensure_ascii=False)+"\n").encode()
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("1822 result mismatch")
    else:
        with path.open("xb") as out:
            out.write(payload)
    print("1822 PASS", hashlib.sha256(payload).hexdigest()[:12])
