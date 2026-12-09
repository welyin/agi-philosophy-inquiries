"""Project ground bands of translated covariant wells and keep failures."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def ground_states(links, width):
    size = len(links)
    states = []
    energies = None
    for start in range(size):
        sites = (start + np.arange(width)) % size
        weights = links[sites[:-1]]
        h = 2*np.eye(width) - np.diag(weights, -1) - np.diag(weights.conj(), 1)
        levels, vectors = np.linalg.eigh(h)
        if energies is None:
            energies = levels
        assert np.allclose(levels, energies)
        state = np.zeros(size, dtype=complex)
        state[sites] = vectors[:, 0]
        states.append(state)
    return states, energies


def path_amplitude(states, steps, sign):
    stride = len(states) // steps
    amplitude = 1+0j
    for j in range(steps):
        before = states[(sign*j*stride) % len(states)]
        after = states[(sign*(j+1)*stride) % len(states)]
        amplitude *= np.vdot(after, before)
    return amplitude


def clean(value):
    return round(float(value), 10)


def evaluate(inp):
    ring = inp["finite_ring"]
    size, width = ring["sites"], ring["well_sites"]
    lattice = np.arange(size)
    # Local rephasing of each vertex changes the individual links.
    frame = np.exp(0.37j*np.sin(2*np.pi*lattice/size))
    shape = np.sin(np.pi*np.arange(1, width+1)/(width+1))
    shape /= np.linalg.norm(shape)
    result = {}
    for k in inp["wilson_choices"]:
        phase = 2*np.pi*inp["charge_exponent"]*k/inp["order"]
        sector = {}
        for gauged in (False, True):
            links = np.ones(size, dtype=complex)
            links[-1] = np.exp(1j*phase)
            if gauged:
                links *= np.roll(frame, -1)*frame.conj()
            states, levels = ground_states(links, width)
            for steps in ring["steps"]:
                assert size % steps == 0
                stride = size // steps
                overlap = np.dot(shape[stride:], shape[:-stride])
                p = overlap**(2*steps)
                cw = path_amplitude(states, steps, 1)
                ccw = path_amplitude(states, steps, -1)
                assert abs(cw - p**0.5*np.exp(1j*phase)) < 2e-12
                assert abs(ccw - cw.conjugate()) < 2e-12
                bright = abs((cw+ccw)/2)**2
                assert abs(bright-p*math.cos(phase)**2) < 1e-12
                row = {"success": clean(p), "bright_per_preparation": clean(bright),
                       "bright_given_success": clean(bright/p),
                       "bright_with_orthogonal_records": clean(p/2)}
                if gauged:
                    assert row == sector[str(steps)]
                sector[str(steps)] = row
        result[str(k)] = sector
    steps = ring["level_readout_steps"]
    p = result["6"][str(steps)]["success"]
    gap = levels[1] - levels[0]
    tau = ring["filter_time_step"]
    assert tau*(levels[-1]-levels[0]) < np.pi
    # Half the worst-case per-filter error allowed by the two-hypothesis gap.
    eps = 3*p/(32*steps)
    times = math.ceil(1/(eps*math.sin(tau*gap/2)))
    return {"transport_results": result, "window_gap": clean(gap),
            "filter_for_steps": steps, "per_step_error_budget": clean(eps),
            "sufficient_time_samples_per_filter": times,
            "max_controlled_dwell_per_filter": clean((times-1)*tau)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("3162 overlap, independent covariant eigenstates and recording checks OK")
    else:
        print(json.dumps(result, indent=2))
