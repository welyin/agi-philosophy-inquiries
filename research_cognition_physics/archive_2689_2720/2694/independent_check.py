"""Direct coherent selector/attenuator circuit plus a held-out signed Gram check."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


I = np.eye(2, dtype=complex)
X = I[::-1]
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
basis = np.array([I, 1j * X, 1j * Y, 1j * Z])


def word(q):
    return np.einsum("a,aij->ij", q, basis)


def amplitude_rotation(c):
    s = np.sqrt(max(0.0, 1 - c*c))
    return np.array([[c, -s], [s, c]])


def overlap(a, b):
    return float(np.trace(a.conj().T @ b).real / 2)


def amplified_gate(u, v, t, norm):
    # Both selectors are retained as actual 2-level systems. Data is last.
    choose = np.kron(amplitude_rotation(np.sqrt(1 - t)), I)
    select = np.zeros((4, 4), dtype=complex)
    select[:2, :2], select[2:, 2:] = u, v
    block = choose.conj().T @ select @ choose
    signal = np.kron(amplitude_rotation(1 / (2 * norm)), block)
    flip = np.diag([-1., -1., 1., 1., 1., 1., 1., 1.])
    result = -signal @ flip @ signal.conj().T @ flip @ signal
    return result


def test_recursive():
    rng = np.random.default_rng(2694)
    source_q = [np.array([1., 0., 0., 0.])]
    for _ in range(5):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        a = rng.uniform(.08, .48)
        source_q.append(np.r_[np.cos(a), v * np.sin(a)])
    words = [word(q) for q in source_q]
    start_count = len(words)
    coefficients = list(np.eye(start_count))
    gram = np.array([[overlap(u, v) for v in words] for u in words])
    max_residual = 0.0
    # Begin with a pair made from distinct sources; subsequent joins use
    # a generated endpoint as the first operand.
    for step in range(32):
        i = 0 if step == 0 else len(words) - 1
        j = int(rng.integers(start_count))
        t = float(rng.uniform(0.05, .95))
        coeff = (1-t)*coefficients[i]+t*coefficients[j]
        norm = float(np.sqrt(coeff @ gram @ coeff))
        gate = amplified_gate(words[i], words[j], t, norm)
        expected = word((coeff / norm) @ np.asarray(source_q))
        np.testing.assert_allclose(gate.conj().T @ gate, np.eye(8), atol=4e-13)
        # A known minus phase matters when the module is itself in a coherent branch.
        columns = gate[:, :2]
        launched = np.vstack([expected, np.zeros((6, 2), complex)])
        max_residual = max(max_residual, float(np.linalg.norm(columns-launched, ord=2)))
        probe = rng.normal(size=(2, 3))+1j*rng.normal(size=(2, 3))
        probe /= np.linalg.norm(probe)
        bypass = np.vstack([probe, np.zeros((6, 3), complex)])
        paths = np.stack([bypass, columns @ probe]) / np.sqrt(2)
        ideal_paths = np.stack([bypass, launched @ probe]) / np.sqrt(2)
        np.testing.assert_allclose(paths, ideal_paths, atol=4e-13)
        # Final local return interferes both paths and is not invariant
        # under giving the controlled gate a spurious scalar minus.
        observed = np.linalg.norm((paths[0]+paths[1])/np.sqrt(2))**2
        predicted = .5*(1+np.vdot(probe, expected @ probe).real)
        np.testing.assert_allclose(observed, predicted, atol=4e-13)
        np.testing.assert_allclose(columns.conj().T @ columns, np.eye(2), atol=4e-13)
        coefficients.append(coeff / norm)
        words.append(columns[:2].copy())
    assert max_residual < 3e-13
    return {"initial_sources": start_count, "recursive_joins": 32,
            "old_partner_dimension": 3, "max_full_column_error": round(max_residual, 12)}


def reflected_catalog():
    a = .31
    matrices = [np.cos(a)*I + 1j*np.sin(a)*p for p in (X, Y, Z)]
    catalogs = [[I, *matrices], [I, *matrices[:2], matrices[2].conj().T]]
    grams = [np.array([[overlap(u, v) for v in cat] for u in cat]) for cat in catalogs]
    np.testing.assert_allclose(grams[0], grams[1], atol=1e-14)
    checks = [overlap(cat[1] @ cat[2], cat[3]) for cat in catalogs]
    np.testing.assert_allclose(checks, [np.cos(a)**3 - np.sin(a)**3,
                                       np.cos(a)**3 + np.sin(a)**3], atol=1e-14)
    return {"starting_angle": a, "max_initial_gram_change": 0.,
            "held_out_product_overlaps": [round(x, 10) for x in checks]}


def approach_antipode():
    result = []
    for delta in (0.2, .02, .002):
        u, v = [-np.cos(delta)*I+1j*np.sin(delta)*p for p in (X,Z)]
        mid_u, mid_v = [(I+q)/(2*np.sin(delta/2)) for q in (u,v)]
        assert np.allclose(mid_u.conj().T@mid_u, I)
        witness = float(np.sqrt(1 - overlap(mid_u, mid_v)**2))
        np.testing.assert_allclose(witness, np.sqrt(1 - np.sin(delta/2)**4), atol=1e-12)
        result.append([delta, round(float(np.linalg.norm(u-v, ord=2)), 10), round(witness, 10)])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = {"round": 2694, "circuit": test_recursive(), "catalogs": reflected_catalog(),
              "antipode_input_and_output_distances": approach_antipode()}
    path = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    print("2694 independent PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
