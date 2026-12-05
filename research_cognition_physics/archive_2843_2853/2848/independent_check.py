"""Independent 24-dimensional scattering and traced-partner check, all trials retained."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
N = 6
PHASES = (0.37, -0.82)


def idx(bank, flavor, work):
    return (2*bank + flavor)*N + work


def choose(bank, levels):
    diagonal = np.zeros(4*N)
    for flavor, level in itertools.product(range(2), levels):
        diagonal[idx(bank, flavor, level)] = 1.
    return np.diag(diagonal)


def unitary():
    ham = np.zeros((4*N, 4*N), complex)
    for i in range(2):
        for k in range(5):
            target, source = idx(1, i, k + (i == 0)), idx(0, i, k)
            ham[target, source] = np.exp(1j*PHASES[i])
            ham[source, target] = np.conjugate(ham[target, source])
    e, v = np.linalg.eigh(ham)
    return (v * np.exp(-1j*np.pi*e/4)) @ v.conj().T


def extract(matrix, bank):
    return matrix.reshape((2, 2, N, -1))[bank]


def singlet_data():
    rng = np.random.default_rng(2848)
    def special_unitary(n):
        q, _ = np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
        q[:, 0] *= np.conj(np.linalg.det(q))
        return q
    eps = np.zeros((3, 3, 3))
    for perm in itertools.permutations(range(3)):
        inversions = sum(perm[i] > perm[j] for i in range(3) for j in range(i+1,3))
        eps[perm] = (-1)**inversions/math.sqrt(6)
    u, v = special_unitary(3), special_unitary(2)
    e2 = np.array([[0, 1],[-1, 0]])
    moved = np.einsum('ai,bj,ck,ijk->abc', u, u, u, eps)
    return float(np.max(abs(moved-eps))), float(np.max(abs(e2@v-v.conj()@e2)))


def compute():
    u = unitary()
    sent = np.zeros((4*N, 2), complex)
    for i in range(2):
        for k in range(5):
            sent[idx(0, i, k), i] = 1/math.sqrt(5)
    outward = choose(1, range(1,5)) @ u @ sent
    returned = choose(0,range(1,4)) @ u.conj().T @ outward
    p_out, p_both = (float(np.trace(x.conj().T @ x).real/2) for x in (outward, returned))
    for x, p in ((outward, p_out), (returned, p_both)):
        assert np.linalg.norm(x.conj().T @ x - p*np.eye(2)) < 1e-14
    source = np.array([[1, 2j, 1-1j],[2, 1j, -1]], dtype=complex)
    source /= np.linalg.norm(source)
    expected_ell = np.exp(1j*np.array(PHASES))[:,None]*source
    def fidelity(data, expected):
        contracted = np.einsum('ir,ijr->j', expected.conj(), data)
        return float(np.vdot(contracted, contracted).real/np.vdot(data,data).real)
    f_out = fidelity(extract(outward@source, 1), expected_ell)
    f_return = fidelity(extract(returned@source, 0), source)
    assert min(f_out, f_return) > 1-1e-13
    # A fine energy record is harmless for the outgoing flavor after filtering,
    # but retains which returned energy shift was applied. Use a Bell input.
    bell = np.eye(2)/math.sqrt(2)
    overlaps = probability = 0.
    for k in range(1,5):
        sub = choose(0,range(1,4)) @ u.conj().T @ choose(1,[k]) @ outward
        vec = extract(sub @ bell, 0)
        mass = np.vdot(vec, vec).real
        probability += mass
        overlaps += mass*fidelity(vec, bell)
    fine = float(overlaps/probability)
    assert abs(fine-0.5)<1e-13 and abs(probability-p_both)<1e-13
    # Reinsert the two old physical energy spacings symbolically, with representative levels.
    eb, ell0, ell1, origin = 5., 1., 1.02, 3.
    step = ell1-ell0
    energy_resid = max(abs((eb+origin+j*step) -
        (el+origin+eb-ell1+(j+(i==0))*step))
        for i,el in enumerate((ell0,ell1)) for j in range(5))
    color, weak = singlet_data()
    assert max(color,weak,energy_resid)<1e-12
    # Charges in units (3B, L, 6Y, 3Q); conjugating reverses all four.
    qqq, ellbar = (3,0,3,0), (0,-1,3,0)
    qor = [[s*a for a in qqq] for s in (1,-1)]
    qend = [[s*a for a in ellbar] for s in (1,-1)]
    assert [v[0]-3*v[1] for v in qor] == [v[0]-3*v[1] for v in qend] == [3,-3]
    assert abs(p_out-.4)<1e-13 and abs(p_both-.15)<1e-13
    # Successively consumed known work, not a catalyst.
    work_out = np.sum(abs(extract(outward@source, 1))**2, axis=(0,2))/p_out
    work_return = np.sum(abs(extract(returned@source, 0))**2, axis=(0,2))/p_both
    return dict(forward_probability=p_out, conditional_return=p_both/p_out,
                joint_return_probability=p_both, forward_partner_fidelity=f_out,
                returned_partner_fidelity=f_return, return_fine_record_Bell_fidelity=fine,
                fine_record_joint_rate=float(probability), outgoing_work_probabilities=work_out.tolist(),
                final_work_probabilities=work_return.tolist(),
                energy_residual=float(energy_resid), color_invariance_residual=color,
                weak_doublet_conjugation_residual=weak, source_3B_L_6Y_3Q=qor, end_3B_L_6Y_3Q=qend)


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    return bool(np.allclose(a,b,rtol=0,atol=3e-13))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    current=compute()
    path=ROOT/'independent_results.json'
    if args.write:
        path.write_text(json.dumps(current,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    if args.check or not args.write:
        assert compare(current,json.loads(path.read_text(encoding='utf-8-sig')))
    print('2848 independent check: p, round trip, fine-record Bell fidelity =',
          *(current[k] for k in ('forward_probability','joint_return_probability','return_fine_record_Bell_fidelity')))
