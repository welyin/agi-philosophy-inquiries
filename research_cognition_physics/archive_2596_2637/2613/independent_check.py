"""Two spatial addresses, two resonant colours, five physical words at M=2."""

import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(5, dtype=complex)
_rt = 1 / math.sqrt(2)
BEAM = np.zeros((5, 5), dtype=complex)
BEAM[:3, :3] = [[.5, _rt, .5], [_rt, 0, -_rt], [.5, -_rt, .5]]
BEAM[3:, 3:] = [[_rt, _rt], [_rt, -_rt]]
ADDRESS = I[[2, 1, 0, 4, 3]]
TRANSFER = I[[3, 1, 4, 0, 2]]
SINGLE = I[[3, 1, 2, 0, 4]]
PHASES = [np.diag(np.exp(2j*math.pi*j*np.array([2, 1, 0, 3, 4])/5)) for j in range(5)]


def push(u, state):
    return u @ state @ u.conj().T


def dephase(state):
    return sum(push(v, state) for v in PHASES)/5


def mix_band(state):
    state = dephase(state)
    state = (state + 2*push(BEAM, state))/3
    return dephase((state + push(ADDRESS, state))/2)


def run(state, duty=0.6, gate=TRANSFER):
    state = mix_band(state)
    return mix_band((1-duty)*state + duty*push(gate, state))


def calculate():
    for u in (BEAM, ADDRESS, TRANSFER, SINGLE, *PHASES):
        assert np.allclose(u.conj().T @ u, I)
    for a in range(5):
        for b in range(5):
            word = I[:, a:a+1] @ I[b:b+1, :]
            assert np.max(abs(run(word)-(I/5 if a == b else 0))) < 2e-14
    low, high = I[:, 0:1] @ I[0:1, :], I[:, 3:4] @ I[3:4, :]
    station_a = np.diag([2, 1, 0, 2, 0])
    single = {}
    for name, state in (("low", low), ("high", high)):
        final = run(state, 1., SINGLE)
        assert abs(np.trace(station_a @ final)-1) < 1e-13
        single[name] = {"upper_band": round(float(np.trace(final[3:, 3:]).real), 10),
                        "one_at_each_station": round(float(final[1, 1].real), 10)}
    def trace_one(state, k):
        words = [(2,0,0,0), (1,1,0,0), (0,2,0,0), (0,0,1,0), (0,0,0,1)]
        reduced = np.zeros((3,3), dtype=complex)
        for i, left in enumerate(words):
            for j, right in enumerate(words):
                if all(left[t] == right[t] for t in range(4) if t != k):
                    reduced[left[k],right[k]] += state[i,j]
        return reduced
    qualified = I/5
    half = I.copy()
    half[0, 0] = half[3, 3] = _rt
    half[0, 3] = half[3, 0] = -1j*_rt
    fringe = {}
    for name, phase in (("negative", -1j), ("uniform", 0j), ("positive", 1j)):
        state = qualified.copy()
        state[0, 3] = phase/5
        state[3, 0] = phase.conjugate()/5
        assert np.min(np.linalg.eigvalsh(state)) >= -1e-15
        assert np.allclose(state.diagonal(), qualified.diagonal())
        for mode in range(4):
            assert np.allclose(trace_one(state, mode), trace_one(qualified, mode))
        fringe[name] = round(float(push(half,state)[3,3].real), 10)
    assert sorted(fringe.values()) == [0, .2, .4]
    paths = 150**2 * 5
    return {"shell_words": 5, "matrix_units_verified": 25,
            "joint_microcanonical": {"upper_band": .4, "one_at_each_station": .2,
                                     "station_energy_in_fundamental_gap": 1.,
                                     "station_energy_variance_in_squared_gap": .8},
            "single_address_full_conversion": single, "half_pulse_high_A": fringe,
            "entropy_loss_of_hidden_phase_in_kB": round(2*math.log(2)/5, 10),
            "registered_instruction_histories": paths, "random_binary_digits": 17,
            "preparation_acceptance_from_17_fair_digits": paths/2**17,
            "minimum_independent_unitary_histories": 25}


out = HERE / "independent_results.json"
blob = (json.dumps(calculate(), ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode()
if "--check" in sys.argv:
    if out.read_bytes() != blob:
        raise SystemExit("stored results differ")
else:
    out.write_bytes(blob)
print(hashlib.sha256(blob).hexdigest()[:12])
