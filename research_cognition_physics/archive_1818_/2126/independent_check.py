"""Remote bit readout with the path label reconstructed from physical edge use."""
import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def calculate():
    paths = []
    for word in product("xy", repeat=5):
        if word.count("y") != 1:
            continue
        vertex = (0, 0)
        support = set()
        for step in word:
            end = (vertex[0] + int(step == "x"), vertex[1] + int(step == "y"))
            support.add((vertex, end))
            vertex = end
        paths.append((word.index("y"), support))
    paths.sort()
    supports = [edges for index, edges in paths]
    neighbours = np.array([[float(len(first ^ second) == 4) for second in supports]
                           for first in supports])
    # The addressed four-edge source write exchanges the first two routes.
    assert len(supports[0] ^ supports[1]) == 4
    read_edge = ((4, 0), (4, 1))
    read = np.diag([float(read_edge in edges) for edges in supports])
    eig, modes = np.linalg.eigh(neighbours)
    tau = math.pi
    prop = (modes * np.exp(-1j*tau*eig)) @ modes.T
    probs = np.diag(prop.conj().T @ read @ prop).real[:2]
    w = math.sqrt(3)*tau
    theory = [((2+math.cos(w)-3*math.cos(tau))/6)**2,
              ((3*math.sin(tau)-math.sqrt(3)*math.sin(w))/6)**2]
    assert np.allclose(probs, theory, atol=1e-14, rtol=0)
    speed_bound = np.linalg.norm(1j*(neighbours@read-read@neighbours), ord=2)
    assert abs(speed_bound-1) < 1e-14
    uniform = np.eye(5)/5
    assert np.max(abs(prop @ uniform @ prop.conj().T-uniform)) < 1e-14
    p_bit = (1+probs[0]-probs[1])/2
    rnd = lambda value: round(float(value), 11)
    return {"route_count":len(supports), "physical_edges":len(set.union(*supports)),
            "initial_sharp_y_edge_0_or_1":True, "read_x":4, "pulse_time_g_over_hbar":"pi",
            "read_one_if_write_0_or_1":list(map(rnd, probs)),
            "equal_prior_decode_success":rnd(p_bit),
            "read_probability_lipschitz":rnd(speed_bound),
            "clock_error_in_scaled_time":0.025,
            "decode_lower_for_this_error":rnd(p_bit-0.025),
            "unprepared_uniform_ground_shell_read":0.2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    raw = json.dumps(calculate(), indent=2, sort_keys=True) + "\n"
    path = HERE / "independent_results.json"
    if checking:
        if path.read_text(encoding="utf8") != raw:
            raise SystemExit("independent results mismatch")
    else:
        path.write_text(raw, encoding="utf8")
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
