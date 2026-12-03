"""Two successive Ca+/CaH+ pairs. Check a witness without assuming independence."""
import argparse
import json
from pathlib import Path

import numpy as np


def projector(v):
    return np.outer(v, v.conj())


def audit():
    # Label the two desired energy histories as 00 and 11 in each code.
    # For the low code the molecular labels have the opposite energy order.
    u, b, d, v = np.eye(4)
    target = (np.kron(u, v) + np.kron(v, u)) / np.sqrt(2)
    cross = np.outer(u, v) + np.outer(v, u)
    single_read = (np.kron(cross, np.eye(4)) + np.kron(np.eye(4), cross)) / 2
    # The columns are ordered by the atom and molecule bits of the FIRST
    # pair; local decoding uses the opposite bits on the second.
    code = np.stack([np.kron(i, j) for i, j in ((u,v),(b,d),(d,b),(v,u))], axis=1)
    keep = code @ code.T
    witness = projector(target) - keep / 2
    dual = witness - single_read / np.sqrt(2) + np.eye(16) / 2
    assert np.linalg.eigvalsh(dual)[0] > -2e-14
    plus = (np.kron(u,u) + np.kron(v,v)) / np.sqrt(2)
    psi = np.sqrt(2/3) * plus + target / np.sqrt(3)
    anti = (np.kron(u,v) - np.kron(v,u)) / np.sqrt(2)
    np.testing.assert_allclose(dual @ psi, 0., atol=1e-15)
    np.testing.assert_allclose(dual @ anti, 0., atol=1e-15)
    np.testing.assert_allclose(psi @ single_read @ psi, 2*np.sqrt(2)/3)
    out = {}
    for label, p, q, contrast in (("13.4_kHz",.50,.45,.78),("855_GHz",.47,.40,.65)):
        rest = 1-p-q
        one = np.diag([p,rest/2,rest/2,q]) + contrast * cross / 2
        weight = contrast / (2 * np.sqrt(2) / 3)
        skew = p - q
        paired = (weight * projector(psi) + skew * projector(np.kron(u,u))
                  + (p+q-skew-weight) * projector(anti)
                  + rest * (projector(np.kron(b,d)) + projector(np.kron(d,b))) / 2)
        for axis in ((0,2),(1,3)):
            np.testing.assert_allclose(paired.reshape(4,4,4,4).trace(axis1=axis[0], axis2=axis[1]),
                                       one, atol=2e-15)
        outcomes = {}
        for name, state in (("independent",np.kron(one,one)),("shared_history",paired)):
            assert np.linalg.eigvalsh(state).min() > -2e-14
            kept = code.T @ state @ code
            rate = float(np.trace(kept))
            obs = float(np.trace(witness @ state))
            pt = kept.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)/rate
            pt_min = float(np.linalg.eigvalsh(pt).min())
            np.testing.assert_allclose(np.trace(single_read @ state), contrast)
            if name == "independent":
                np.testing.assert_allclose(rate, 2*(p*q+rest**2/4))
                np.testing.assert_allclose(obs, (contrast**2-rest**2)/4)
            if label == "855_GHz":
                assert (pt_min < 0) == (name == "independent")
            outcomes[name] = {"acceptance":round(rate,9), "raw_witness":round(obs,9),
                              "accepted_fidelity":round(.5+obs/rate,9),
                              "accepted_partial_transpose_min":round(pt_min,9)}
        out[label] = {"marginal_contrast":contrast,
                      "raw_witness_unconditional_lower_bound": round(contrast/np.sqrt(2)-.5,9),
                      "examples_with_identical_full_single_pair_states":outcomes}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = audit()
    if parser.parse_args().check:
        assert result == json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
        print("2202 verified two-pair fixed-energy witness, phase alignment and equal-marginal separable alternative")
    else:
        print(json.dumps(result, indent=2))
