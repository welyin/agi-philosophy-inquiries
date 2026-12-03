"""First authorized recombination along a Gauss string with the paid source present."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PULSE_SCALE = math.sqrt(3)
H = np.array([[1., -1., 0.], [-1., 2., -1.], [0., -1., 3.]])
ENERGIES, MODES = np.linalg.eigh(H)
START = np.array([0., 0., 1.], dtype=complex)


def propagator(angle):
    # Removing 2I is one common phase on every surviving amplitude.
    phases = np.exp(-1j * (ENERGIES-2) * angle / PULSE_SCALE)
    return (MODES * phases) @ MODES.conj().T


def probes(angles, resolve_far=False):
    # Paths remain coherent on sites 2,3 unless a second, physical detector is enabled.
    survivors = [START]
    first_hits = []
    for angle in angles:
        evolved = [propagator(angle) @ state for state in survivors]
        first_hits.append(sum(abs(state[0])**2 for state in evolved))
        survivors = []
        for state in evolved:
            state[0] = 0
            if resolve_far:
                survivors.extend([state*np.array([0, 1, 0]), state*np.array([0, 0, 1])])
            else:
                survivors.append(state)
    missed = sum(np.vdot(state, state).real for state in survivors)
    assert abs(sum(first_hits) + missed - 1) < 1e-12
    return first_hits, missed


def read_energy(angle):
    state = propagator(angle) @ START
    split = [state*np.array([1, 0, 0]), state*np.array([0, 1, 1])]
    def delta(observable):
        before = np.vdot(state, observable@state).real
        after = sum(np.vdot(v, observable@v).real for v in split)
        return after-before
    assert abs(delta(np.diag(np.diag(H)))) < 1e-14
    return delta(H)


def rational(value):
    result = Fraction(float(value)).limit_denominator(10**6)
    assert abs(float(result)-value) < 5e-13
    return str(result)


def compute():
    cases = {}
    for name, angles in {"half_half": [math.pi, math.pi],
                         "quarter_three_quarters": [math.pi/2, 3*math.pi/2]}.items():
        coarse, miss = probes(angles)
        fine, fine_miss = probes(angles, resolve_far=True)
        cases[name] = {
            "first_hit": list(map(rational, coarse)),
            "hit_by_second": rational(1-miss),
            "if_also_distinguish_far_site_hit_by_second": rational(1-fine_miss),
            "first_meter_delta_open_chain_energy_over_t": rational(read_energy(angles[0])),
            "without_intermediate_meter_final_site_1": rational(abs((propagator(sum(angles))@START)[0])**2),
        }
        assert abs(fine[0]-coarse[0]) < 1e-13
    assert cases["half_half"]["hit_by_second"] == "40/81"
    assert cases["quarter_three_quarters"]["hit_by_second"] == "13/81"
    assert cases["half_half"]["if_also_distinguish_far_site_hit_by_second"] == "56/81"
    assert cases["quarter_three_quarters"]["if_also_distinguish_far_site_hit_by_second"] == "29/81"
    assert cases["half_half"]["first_meter_delta_open_chain_energy_over_t"] == "-8/9"
    assert cases["quarter_three_quarters"]["first_meter_delta_open_chain_energy_over_t"] == "-2/9"
    half, _ = probes([math.pi] * 12)
    assert all(abs(h - 4/9 * (1/9)**j) < 1e-13 for j,h in enumerate(half))
    dark = np.array([0, 1, -1]) / math.sqrt(2)
    assert abs(abs(np.vdot(dark, propagator(math.pi)@dark))-1) < 1e-13
    rescued = abs((propagator(math.pi/2)@dark)[0])**2
    _, quarter_miss = probes([math.pi/2]*24)
    return {
        "units": "t=f=K/2; angle=sqrt(f^2+2*t^2)*tau/hbar; n=1,2,3",
        "scheduled_probes": cases, "eventual_hit_on_half_period_grid": "1/2",
        "conditional_rescue_of_asymptotic_dark_by_one_quarter": rational(rescued),
        "quarter_grid_hit_by_24_checks": round(1-quarter_miss, 12),
        "eventual_hit_on_quarter_period_grid": 1,
        "independent_finite_protocol_separation": "1/3",
        "ideal_signed_difference_first_meter_energies_in_t": "-2/3",
        "lower_gap_if_per_slot_angle_and_instrument_errors_each_0_01": round(1/3-4*(.01+.01),12),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    serialized = json.dumps(compute(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    destination = HERE/"independent_results.json"
    if opts.check:
        if destination.read_text(encoding="utf-8") != serialized:
            raise SystemExit("independent results differ")
    else:
        destination.write_text(serialized, encoding="utf-8", newline="\n")
    print(hashlib.sha256(serialized.encode()).hexdigest()[:12])
