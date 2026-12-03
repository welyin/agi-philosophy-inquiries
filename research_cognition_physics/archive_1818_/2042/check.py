"""A physical cold-return tomography menu on the six-spin singlet."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
PAIRS = list(itertools.combinations(range(6), 2))


def close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-10, rtol=0)


def vector_for(pairing):
    entries = []
    for word in itertools.product((0, 1), repeat=6):
        entries.append(math.prod(word[j]-word[i] for i, j in pairing))
    return np.array(entries, dtype=int)


def carrier():
    valence = np.column_stack([vector_for(p) for p in CFG["valence_basis_zero_based"]])
    g = valence.T @ valence
    v, _ = np.linalg.qr(valence)
    swap = []
    for i, j in PAIRS:
        moved = valence.reshape((2,)*6+(5,)).swapaxes(i, j).reshape(64, 5)
        coeff = np.rint(np.linalg.solve(g, valence.T @ moved)).astype(int)
        assert np.array_equal(valence @ coeff, moved)
        swap.append(coeff)
    return valence, g, v, swap


def hvec(a, normalized=True):
    i, j = np.triu_indices(5, 1)
    s = math.sqrt(2) if normalized else 1
    return np.r_[np.diag(a).real, s*a[i, j].real, s*a[i, j].imag]


def add_mod(row, basis, p):
    new = np.rint(row).astype(np.int64) % p
    for i, base in sorted(basis.items()):
        new = (new-new[i]*base) % p
    nz = np.flatnonzero(new)
    if len(nz) == 0:
        return False
    pivot = int(nz[0])
    basis[pivot] = (new*pow(int(new[pivot]), -1, p)) % p
    return True


def add_integer(row, basis):
    """Exact row reduction over Q, with primitive integer representatives."""
    x = [int(round(float(a))) for a in row]
    for j, v in sorted(basis.items()):
        if x[j]:
            a, b = v[j], x[j]
            x = [a*s-b*t for s,t in zip(x,v)]
            divisor = math.gcd(*x)
            if divisor:
                x = [s//divisor for s in x]
    for j, a in enumerate(x):
        if a:
            basis[j] = x
            return


def positive_leading_minors(matrix):
    """Bareiss elimination on a symmetric integer matrix, without pivoting."""
    a = [[int(v) for v in row] for row in matrix]
    last, minors = 1, []
    for col in range(len(a)):
        pivot = a[col][col]
        assert pivot > 0
        minors.append(pivot)
        for i in range(col+1, len(a)):
            for j in range(col+1, len(a)):
                value = pivot*a[i][j]-a[i][col]*a[col][j]
                assert value % last == 0
                a[i][j] = value//last
        last = pivot
    return minors


def label(i):
    return ''.join(str(j+1) for j in PAIRS[i])


def menu(g, swap, projections):
    # Integer numerators 2P and 2D. Using the bra metric G turns a
    # quadratic form in the nonorthogonal valence basis into Q† G(2P) Q.
    p = CFG["certification_prime"]
    eye = np.eye(5, dtype=int)
    p2 = [eye-s for s in swap]
    d2 = [2*eye+(1j-1)*b for b in p2]
    gates = [np.eye(5)+(1j-1)*a for a in projections]
    pivots = {}
    assert add_mod(hvec(g, False), pivots, p)
    exact = {}
    add_integer(hvec(g, False), exact)
    found, vectors, integer_effects, depth_rank = [], [], [], []
    for depth in range(3):
        for word in itertools.product(range(15), repeat=depth):
            q = eye
            inv = eye
            unitary = eye
            for k in word:
                q = d2[k] @ q
                inv = inv @ d2[k].conj()
                unitary = gates[k] @ unitary
            for k in range(15):
                row = hvec(q.conj().T @ g @ p2[k] @ q, False)
                add_integer(row, exact)
                if add_mod(row, pivots, p):
                    found.append({"phase": [label(i) for i in word], "read": label(k)})
                    effect = unitary.conj().T @ projections[k] @ unitary
                    vectors.append(hvec(effect-.4*eye))
                    lifted = (160//(2*4**depth))*(inv@p2[k]@q)-64*eye
                    close(lifted, np.rint(lifted.real)+1j*np.rint(lifted.imag))
                    integer_effects.append(lifted)
            if len(pivots) == 25:
                break
        depth_rank.append(len(pivots))
        assert len(exact) == len(pivots)
        if depth == 1:
            reverse_and_reflect = {k: list(v) for k,v in exact.items()}
            for z in (-1j, -1):
                for b0, b1 in itertools.product(p2, repeat=2):
                    q = 2*eye+(z-1)*b0
                    add_integer(hvec(q.conj().T@g@b1@q, False), reverse_and_reflect)
            assert len(reverse_and_reflect) == len(exact) == 20
        if len(pivots) == 25:
            break
    assert len(found) == 24
    svals = np.linalg.svd(vectors, compute_uv=False)
    gram_numerators = np.array([[np.trace(a@b) for a in integer_effects]
                               for b in integer_effects])
    close(gram_numerators, np.rint(gram_numerators.real))
    gram_int = np.rint(gram_numerators.real).astype(int)
    close(gram_int/160**2, np.array(vectors)@np.array(vectors).T)
    minors = positive_leading_minors(gram_int-576*np.eye(24, dtype=int))
    return found, depth_rank, svals[-1], minors[-1]


def run():
    previous = json.loads((HERE / CFG["previous_source"]).read_bytes())
    assert previous["bath_gap_over_leg_energy"] == 2
    valence, gram, orth, swap = carrier()
    old = runpy.run_path(str(HERE / CFG["old_contact"]))
    singlets = runpy.run_path(str(HERE / CFG["old_singlets"]))
    original = singlets["singlet_basis"](6)
    rotation = original.conj().T @ orth
    close(rotation.conj().T @ rotation, np.eye(5))
    embeddings = old["embed_pairs"](singlets)
    projections = []
    for n, pair in enumerate(PAIRS):
        w = embeddings[pair]
        projector = rotation.conj().T @ w @ w.conj().T @ rotation
        close(projector.imag, 0)
        projector = projector.real
        close(orth.T @ valence @ (np.eye(5)-swap[n])/2,
              projector @ orth.T @ valence)
        projections.append(projector)
        contact = old["contact"](w, math.pi/2)
        # Start and end in (six legs, empty physical cold slot). Four/hot
        # and six/cold energies coincide with the detuning switched off.
        cold6 = [2*i for i in range(2, 7)]
        local_phase = np.diag([1., 1j]*7)
        compiled = contact.conj().T @ local_phase @ contact
        empty = np.eye(14)[:, cold6]
        gate = np.eye(5)+(1j-1)*(w@w.conj().T)
        close(compiled @ empty, empty @ gate)
        # Within the resonant total shell the common phase gauge makes
        # every bare real leg contact a real orthogonal transformation.
        total = [1, 3] + cold6
        gauge = np.diag([1j]*2+[1.]*5)
        close((gauge.conj().T @ contact[np.ix_(total,total)] @ gauge).imag, 0.)
    eye = np.eye(5)
    named = CFG["physical_pairs_one_based"]
    axis, target = [tuple(x-1 for x in named[n]) for n in
                    ("phase_contact", "read_and_exceptional_preparation")]
    a, b = projections[PAIRS.index(axis)], projections[PAIRS.index(target)]
    d = eye + (1j-1)*a
    star = [projections[j] for j, pair in enumerate(PAIRS)
            if CFG["star_center_one_based"]-1 in pair]
    base = sum(star)/10
    close(base, eye/5)
    out = []
    for sign in (1, -1):
        trial = np.zeros((5,5), complex)
        for pair in [pair for pair in PAIRS if 5 in pair]:
            mat = projections[PAIRS.index(pair)]/2
            plus = (sign == 1) != (pair == target)
            gate = d if plus else d.conj().T
            trial += gate @ mat @ gate.conj().T / 5
        close(trial, base - sign*1j*(a@b-b@a)/5)
        close([np.trace(proj@trial) for proj in projections], [.4]*15)
        rate = float(np.trace(b @ d @ trial @ d.conj().T).real)
        eigs = np.linalg.eigvalsh(trial)
        out.append({"cold_rate": rate, "spectrum": list(eigs),
                    "conditional_entropy_deficit_nats":
                        (math.log(5)+sum(x*math.log(x) for x in eigs))/2})
    close([r["cold_rate"] for r in out], [.55, .25])
    for prep, analyzer in [(math.pi/7, math.pi/3), (-math.pi/2, math.pi/4), (0.,1.)]:
        plus = eye+(np.exp(1j*prep)-1)*a
        minus = plus.conj().T
        trial = base+(minus@b@minus.conj().T-plus@b@plus.conj().T)/10
        analyze = eye+(np.exp(1j*analyzer)-1)*a
        close(np.trace(b@analyze@trial@analyze.conj().T),
              .4+.15*math.sin(prep)*math.sin(analyzer))
    settings, depth_rank, least, minor = menu(gram, swap, projections)
    return {"valence_gram": gram.tolist(), "rank_including_trace": depth_rank,
            "minimal_binary_settings_without_prior": settings,
            "least_singular_HS_24_settings": least,
            "integer_PD_last_minor": str(minor),
            "proved_min_singular_lower": .15,
            "uniform_cold_rate_error_0p001_entropy_deficit_bound_nats":
                .5*math.log1p(120*.001**2/.15**2),
            "original_hidden_at_least_one_return_difference": .15*math.sqrt(2)/(5*math.sqrt(24)),
            "simultaneous_24_settings_95pct_hoeffding_counts_eps0p001":
                math.ceil(math.log(48/.05)/(2*.001**2)),
            "named_conjugate_preparations": out, "uniform_cold_rate": .4}


def tidy(x):
    if isinstance(x, dict):
        return {k: tidy(v) for k,v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 11)
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = tidy(run())
    encoded = json.dumps(result, indent=2, ensure_ascii=False)+"\n"
    destination = HERE/"results.json"
    if args.check:
        assert json.loads(destination.read_bytes()) == result
    else:
        with destination.open("w", encoding="utf-8", newline="\n") as out:
            out.write(encoded)
    print("2042", hashlib.sha256(encoded.encode()).hexdigest()[:12])
