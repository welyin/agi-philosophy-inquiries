"""Can the registered heat ports distinguish transport hidden from the conditional probes?"""

import argparse
import hashlib
import json
import math
import runpy
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_bytes())
OLD = json.loads((HERE / SPEC["propagation_input"]).read_bytes())
I = np.eye(2)
N = np.diag([0., 1.])
S = np.eye(4)[[0, 2, 1, 3]]
N_B = np.kron(I, N)
FLOW = 1j * (S @ N_B - N_B @ S)


def equal(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=6e-13)


def pulse(theta):
    return math.cos(theta) * np.eye(4) - 1j * math.sin(theta) * S


def evolve(unitary, rho):
    return unitary @ rho @ unitary.conj().T


def tr(rho, observable):
    return float(np.trace(rho @ observable).real)


def W_gate(gate, link):
    # Coordinates W,A,B. Move the W-B gate across explicit A and B wires.
    adjacent = np.kron(gate, I)
    perm = np.kron(I, S)
    return adjacent if link == "WA" else perm @ adjacent @ perm


def run():
    angle = lambda key: float(Fraction(SPEC[key])) * math.pi
    theta, phi = angle("first_WB_angle_over_pi"), angle("analysis_WB_angle_over_pi")
    choices = [math.pi * float(Fraction(t)) for t in SPEC["optional_WB_angle_over_pi"]]
    t = Fraction(OLD["time"])
    gap = Fraction(2) * Fraction(OLD["allocation_gain"])
    assert list(map(Fraction, SPEC["observation_time_and_difference_norm"])) == [t, gap]
    lower = 1 - (t * gap)**2 / 2
    p = float(Fraction(SPEC["thermal_excitation_probability"]))
    assert OLD["beta_gap"] == "ln(3)" and p == .25
    # Re-use original two readout cycles and test the exact restored-wire identity.
    seed = HERE.parents[2] / "猜想/知行闭环的分化与物质生成猜想/闭环分化验证"
    sys.path.insert(0, str(seed))
    original = runpy.run_path(str(seed / "public_choice_quantum_return.py"))
    original["run"]()
    move = W_gate(S, "WA")
    analyze = move @ W_gate(pulse(phi), "WB") @ move
    equal(analyze, np.kron(I, pulse(phi)))
    thermal = np.diag([1-p, p])
    blank = np.diag([1., 0.])
    diag0 = np.diag([0, 1, -1, 0])
    mask = np.diag(diag0)[:, None] == np.diag(diag0)[None, :]
    rows = {}
    for r in SPEC["conditional_public_bit"]:
        known = np.diag([1-r, r])
        initial_AB = np.kron(known, thermal)
        initial_WAB = np.kron(np.kron(known, blank), thermal)
        histories = []
        for slot in choices:
            gates = move @ W_gate(pulse(slot), "WB") @ W_gate(pulse(theta), "WB")
            rho = evolve(pulse(theta + slot), initial_AB)
            equal(evolve(gates, initial_WAB), np.kron(blank, rho))
            histories.append(rho)
        first, other = histories
        equal(first * mask, other * mask)
        distance = np.abs(np.linalg.eigvalsh(first - other)).sum() / 2
        equal(distance, abs(r-p))
        b_steps = [tr(evolve(pulse(phi), h), N_B) for h in histories]
        equal(b_steps, [r, p])
        equal([tr(h, FLOW) for h in histories], [r-p, p-r])
        # Current prediction and inversion throughout the full reachable disk.
        angles = np.arange(29) * math.pi / 29
        ensembles = [[(1., a)] for a in angles]
        ensembles += [[(.25, a), (.75, a+.893)] for a in angles]
        for ensemble in ensembles:
            rho = sum(w * evolve(pulse(a), initial_AB) for w, a in ensemble)
            b = tr(rho, N_B)
            b1 = tr(evolve(pulse(phi), rho), N_B)
            c = 1 - 2 * (b-p)/(r-p)
            s = 2 * (b1-p)/(r-p) - 1
            equal(c + 1j*s, sum(w*np.exp(2j*a) for w, a in ensemble))
            recon = ((1+c)*initial_AB + (1-c)*evolve(S, initial_AB)
                     - 1j*s*(S @ initial_AB - initial_AB @ S)) / 2
            equal(recon, rho)
            equal(tr(rho, FLOW), (r-p)*s)
        rows[str(r)] = dict(
            heat_per_gap=(r-p)/2,
            early_B_population=(r+p)/2,
            currents_in_units_of_gain_gap_over_hbar=[r-p, p-r],
            B_populations_after_half_swap=[r,p],
            pre_geometry_AB_trace_distance=abs(r-p),
            guaranteed_B_probability_separation_after_geometry=float(lower)*abs(r-p),
        )
    return {
        "branches": rows,
        "spectral_overlap_real_part_floor": str(lower),
        "post_geometry_equal_prior_success_floor_by_r":
            [(1+rows[str(r)]["guaranteed_B_probability_separation_after_geometry"])/2
             for r in SPEC["conditional_public_bit"]],
        "original_W_wire_restored_for_all_inputs": True,
        "two_calorimeter_reconstruction_histories": len(ensembles)*2,
        "optional_pulse_action_difference_over_hbar": "pi/2",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = run()
    content = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode()
    out = HERE / "results.json"
    if args.check:
        if json.loads(out.read_bytes()) != result:
            raise SystemExit("1821 results differ")
    else:
        with out.open("xb") as handle:
            handle.write(content)
    print("1821 PASS", hashlib.sha256(content).hexdigest()[:12])
