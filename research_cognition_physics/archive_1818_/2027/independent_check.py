"""Relational orientation of two independently filtered three-address samples."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
E0 = np.eye(3)[0]
REAL_PLUS = (E0 + np.eye(3)[1])/np.sqrt(2)


def close(x, y):
    np.testing.assert_allclose(x, y, atol=3e-12, rtol=0)


def prep(sign, beta):
    shift = np.roll(np.eye(3), 1, axis=0)
    phase = np.exp(1j*sign*np.pi/6)
    h = 3*np.eye(3) + phase*shift + phase.conjugate()*shift.T
    levels, vectors = np.linalg.eigh(h)
    close(levels, [3-np.sqrt(3), 3, 3+np.sqrt(3)])
    if beta is None:
        weights = np.array([1., 0., 0.])
        success = 1/3
    else:
        envelope = np.exp(-beta*levels)
        weights = envelope/envelope.sum()
        success = envelope.mean()
    rho = (vectors*weights) @ vectors.conj().T
    trace = np.trace(np.outer(E0,E0) @ np.outer(REAL_PLUS,REAL_PLUS) @ rho)
    close(trace.imag, -sign*np.sqrt(3)*(weights[0]-weights[1])/12)
    return weights, vectors, trace, success


def joint_swap(vector, first, second):
    return vector.swapaxes(first,second).swapaxes(first+3,second+3)


def correlations(left, right, reverse_right):
    """Exact six-packet state vectors. All first and last signs are counted."""
    totals = np.zeros(3)
    for wa, ga in zip(left[0], left[1].T):
        for wb, gb in zip(right[0], right[1].T):
            if wa*wb == 0:
                continue
            b = [E0, REAL_PLUS, gb]
            vec = np.array(1)
            for state in [E0, REAL_PLUS, ga] + (b[::-1] if reverse_right else b):
                vec = np.multiply.outer(vec, state)
            coarse = fine = total = 0.
            for s in (1,-1):
                post = (vec + s*joint_swap(vec,0,1))/2
                total += np.vdot(post,post).real
                coarse += s*np.vdot(post,joint_swap(post,1,2)).real
                # Recording one local sign first resolves both signs given their product.
                for a in (1,-1):
                    resolved = (post + a*post.swapaxes(0,1))/2
                    fine += s*np.vdot(resolved,joint_swap(resolved,1,2)).real
            totals += wa*wb*np.array([coarse,fine,total])
    za = left[2]
    zb = right[2].conjugate() if reverse_right else right[2]
    close(totals, [(za*zb).real,za.real*zb.real,1])
    return totals[:2]


def run():
    raw = runpy.run_path(str(HERE.parent/"2009"/"independent_check.py"))
    leaves, _, _ = raw["prepared_leaf_pairs"](1)
    code = raw["block"](leaves,1)
    q = np.linalg.norm(code)**2
    close(code, code[0,0]*np.eye(3))
    close(q, 3/8)
    ancilla = code[:2,:2]
    bell_rate = np.linalg.norm(ancilla)**2
    close(bell_rate, 1/4)
    close(ancilla @ ancilla.conj().T/bell_rate, np.eye(2)/2)
    rows = []
    for name, beta_a, beta_b, sign_b in (
        ("same_ground",None,None,1), ("mirrored_ground",None,None,-1),
        ("two_temperatures",0.4,0.8,1), ("two_temperatures_mirrored",0.4,0.8,-1),
        ("one_uniform",0.,0.8,1)):
        left, right = prep(1,beta_a), prep(sign_b,beta_b)
        direct = correlations(left,right,False)
        reversed_ = correlations(left,right,True)
        difference = direct-reversed_
        spectral_factor = (left[0][0]-left[0][1])*(right[0][0]-right[0][1])
        close(difference, [-sign_b*spectral_factor/24,0])
        exposure = (q/3)**4 * (q*left[3]) * (q*right[3]) * bell_rate
        if beta_a is None:
            close(exposure, float(Fraction(1,1048576)))
        rows.append(dict(source=name, normal=round(direct[0],12), reversed=round(reversed_[0],12),
                         signed_difference=round(difference[0],12) or 0.0, fine_read_difference=0,
                         spectral_factor=round(spectral_factor,12),
                         one_shot_prepared_fraction=round(exposure,15)))
    return dict(bell_from_one_root=round(bell_rate,12), trials=rows,
                random_common_hand_ground_difference=str(Fraction(-1,24)),
                random_independent_hands_ground_difference=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    recomputed = run()
    output = json.dumps(recomputed,indent=2,ensure_ascii=False)+"\n"
    result = HERE/"independent_results.json"
    if parser.parse_args().check:
        if json.loads(result.read_bytes()) != recomputed:
            raise SystemExit("Saved double exchange calculation differs")
    else:
        result.write_text(output,encoding="utf-8")
    print("2027 independent",hashlib.sha256(output.encode()).hexdigest()[:12])
