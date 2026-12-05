"""Cross-task halving on a noisy five-level S^3 address, with finite exact witnesses."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def density(q, visibility):
    rho = np.eye(5)
    rho[0, 1:] = visibility * q
    rho[1:, 0] = visibility * q
    return rho / 5


def score_basis(x, y, n, prime):
    # Frequencies 0,+/-1,...,+/-n in a real cosine/sine basis.
    v, w = 1, 0
    row = [1]
    for _ in range(n):
        v, w = (v*x - w*y) % prime, (v*y + w*x) % prime
        row.extend([v, w])
    return row


def rank(rows, p):
    a = [[n % p for n in row] for row in rows]
    piv = 0
    for k in range(len(a[0])):
        ix = next((i for i in range(piv, len(a)) if a[i][k]), None)
        if ix is None:
            continue
        a[piv], a[ix] = a[ix], a[piv]
        inv = pow(a[piv][k], -1, p)
        for j in range(piv+1, len(a)):
            z = (a[j][k]*inv) % p
            a[j] = [(b-z*c) % p for b,c in zip(a[j],a[piv])]
        piv += 1
    return piv


def finite_witness(n, denominator, p):
    rows = []
    for j in range(1, 4*n+4):
        z = j*pow(denominator, -1, p) % p
        scale = pow(1+z*z, -1, p)
        ch, sh = ((1-z*z)*scale) % p, (2*z*scale) % p
        base = score_basis((ch*ch-sh*sh) % p, (2*ch*sh) % p, n, p)
        target = (pow(2, -1, p) + 3*pow(25, -1, p)*ch) % p
        rows.append(base + [(-target*b) % p for b in base])
    result = rank(rows, p)
    assert result == 4*n+2
    return {"stocks":n,"distinct_known_tests":len(rows),"rational_rank":result}


def main():
    settings = json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
    rng = np.random.default_rng(settings["seed"])
    v = 3/5
    errors = []
    for _ in range(settings["rotation_cases"]):
        q, r = rng.normal(size=(2,4))
        q /= np.linalg.norm(q)
        r = q + 0.08*r
        r /= np.linalg.norm(r)
        frame, _ = np.linalg.qr(rng.normal(size=(4,4)))
        if np.linalg.det(frame) < 0:
            frame[:,0] *= -1
        big = np.eye(5)
        big[1:,1:] = frame
        errors += [np.linalg.norm(density(frame@q,v) - big@density(q,v)@big.T),
                   abs(np.sum(np.abs(np.linalg.eigvalsh(density(q,v)-density(r,v))))/2 - v*np.linalg.norm(q-r)/5)]
        assert np.min(np.linalg.eigvalsh(density(q,v))) > 0.07
        mid = (q+r)/np.linalg.norm(q+r)
        errors.append(np.linalg.norm((frame@q+frame@r)/np.linalg.norm(frame@q+frame@r) - frame@mid))
    effect = np.eye(5)/2
    effect[0,1] = effect[1,0] = 0.5
    for t in np.linspace(-0.4,0.4,49):
        for depth in (0,1,2,5):
            s = t/2**depth
            q = np.array([np.cos(s),np.sin(s),0,0])
            errors.append(abs(np.trace(effect@density(q,v)) - (0.5+v*np.cos(s)/5)))
    assert max(errors) < 1e-12
    # With two incommensurate frequencies the relevant algebra is Z^2, not one clock.
    tests = {}
    for a,b in ((8,12),(12,0),(0,16),(1,1)):
        depth = 1
        while a % 2**depth == 0 and b % 2**depth == 0:
            depth += 1
        tests[f"{a}+{b}sqrt(2)"] = depth
    return {"round":2717,"five_level_min_eigenvalue":"2/25","exact_finite_witnesses":[
                finite_witness(n, settings["denominator"], settings["mod_prime"]) for n in settings["sample_budgets"]],
            "t_j":"4 atan(j/100000)","modular_prime":settings["mod_prime"],"actual_ledger_and_covariance_error":"<1e-12",
            "first_depth_outside_Z_plus_sqrt2_Z":tests}


if __name__=="__main__":
    result=json.dumps(main(),indent=2)+"\n"
    dest=ROOT/"results.json"
    if "--check" in sys.argv:
        assert dest.read_text(encoding="utf8")==result
    else:
        dest.write_text(result,encoding="utf8")
    print(hashlib.sha256(result.encode()).hexdigest()[:12])
