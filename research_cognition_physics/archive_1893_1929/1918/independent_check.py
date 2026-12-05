"""Funded locked Wilson orbit, heralded single winding, charge-symmetrized echo."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def energy(n, m):
    return n*n + int(m % 3 != 0)


def orbit(n, d, budget):
    m = (d-n) % 3
    w = budget-energy(n, m)
    assert w >= 0
    return n, m, w


def quadratures():
    # The fixed five-flux cycle only completes the finite matrix to a unitary.
    # No tested arm uses the wrap. All physical steps there are ordinary ±1.
    ns = [-2, -1, 0, 1, 2]
    states = [orbit(n, d, 5) for d in range(3) for n in ns]
    eye = np.eye(len(states))
    forward = np.zeros_like(eye)
    for i, (n, m, _) in enumerate(states):
        dn = ns[(ns.index(n)+1) % len(ns)]
        j = states.index(orbit(dn, (m+n) % 3, 5))
        forward[j, i] = 1
    ancilla = eye[:, [states.index(orbit(0,d,5)) for d in range(3)]]
    flags = {}
    for sign in (-1, 1):
        her = (eye+sign*forward) @ ancilla / 2
        assert np.allclose(her.T@her, np.eye(3)/2)
        ket = math.sqrt(2)*her
        # Two arms +1 / -1 test the second moment without a +3 buffer.
        one = ket.T @ forward @ ket
        two = (forward.T @ ket).T @ (forward @ ket)
        assert np.allclose(one, sign*np.eye(3)/2) and np.allclose(two, 0)
        positive = (eye+forward)@ket/2
        assert np.allclose(positive.T@positive, (0.5+sign/4)*np.eye(3))
        flags[str(sign)] = {"probability_first": .5, "next_unit_loop_plus": .5+sign/4,
                            "next_opposed_loop_plus": .5, "max_total_energy_kappa": 5}
    return flags


def echoes():
    rows = {}
    for name, x in (("pi_over_2", math.pi/2), ("pi", math.pi), ("two_pi_over_3", 2*math.pi/3)):
        r = {}
        for s in (-1, 1):
            dif = []
            for m in range(3):
                init = orbit(0, m, 2)
                plus, minus = orbit(s, m, 2), orbit(-s, m, 2)
                assert init[2] >= 0 and plus[2] >= 0 and minus[2] >= 0
                dif.append(energy(*plus[:2])+energy(*minus[:2])-2*energy(*init[:2]))
            assert dif == [4,1,1]
            relative = np.exp(-1j*x*np.asarray(dif))
            for prep, p in (("magnet_off",[1,0,0]), ("magnet_on",[1/9,4/9,4/9])):
                c = np.dot(p,relative)
                r[prep] = {"minus_probability": round(float(1-c.real)/2,10),
                           "imag_visibility": round(float(c.imag),10)+0.}
        rows[name] = r
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    val={"unit_loop_prepared_on_same_material": quadratures(),
         "two_waits_kappa_t_each": echoes(),
         "both_clocks_run_minus_port_all_delays": 0}
    data=(json.dumps(val,indent=2,sort_keys=True)+"\n").encode()
    file=HERE/"independent_results.json"
    if args.check:
        if file.read_bytes()!=data:
            raise SystemExit("comparison failed")
    else:
        file.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
