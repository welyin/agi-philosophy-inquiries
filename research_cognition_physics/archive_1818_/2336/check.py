"""Named three-leaf chiral contact, real spectroscopy and directional partner readout."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent


def rounded(x):
    a = np.asarray(x, dtype=float).round(10)
    return np.where(a == 0, 0., a).tolist()


def exchange(i, j):
    swap = np.eye(64).reshape((2,)*6+(64,)).swapaxes(i,j).reshape(64, 64)
    return swap/2 - np.eye(64)/4


def triple_spin():
    """Direct Levi-Civita construction, independent of the swap commutator."""
    spins = [np.array([[0,1],[1,0]])/2, np.array([[0,-1j],[1j,0]])/2, np.diag([1,-1])/2]
    out = np.zeros((64,64),complex)
    for p in itertools.permutations(range(3)):
        inv = sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))
        term = np.array([1.])
        for axis in p:
            term = np.kron(np.kron(term, spins[axis]), np.eye(2))
        out += (-1)**inv * term
    return out


def propagate(h, time):
    e, v = np.linalg.eigh(h)
    return (v*np.exp(-1j*time*e)) @ v.conj().T


def variance_sum(values):
    return np.sum((values-values.mean())**2)


def main():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    old = json.loads((HERE/cfg['contact_calibration']).read_bytes())
    gap = cfg['gap_in_J']
    assert gap == old['gap_d_over_J']
    basis = runpy.run_path(str(HERE/cfg['six_spin_basis']))['physical_basis']()
    # Physical T in the old frame is imaginary. Choose a real representative for it.
    basis[:,4] *= 1j
    np.testing.assert_allclose(basis.imag,0,atol=1e-14)
    basis = basis.real
    i64 = np.eye(64)
    ka, kb = exchange(0,2), exchange(2,4)
    n = sum(exchange(i,i+1)+.75*i64 for i in (0,2,4))
    c = triple_spin()
    np.testing.assert_allclose(c, 1j*(ka@kb-kb@ka))
    q = basis.T @ c @ basis
    q_code = q[1:4,1:4]
    np.testing.assert_allclose(q_code, .25j*np.array([[0,1,-1],[-1,0,1],[1,-1,0]]),atol=1e-12)
    np.testing.assert_allclose(np.trace(q@q), .75)
    np.testing.assert_allclose(c@basis, basis@q, atol=1e-14)
    x,y = cfg['bare_pair_strengths_in_J']
    def bare(x,y):
        return gap*n+x*ka+y*kb
    kappa, t = cfg['chiral_magnitude_in_J'], cfg['time_in_hbar_over_J']
    base = basis.T@bare(x,y)@basis
    forward = np.roll(np.eye(3),1,axis=0)
    eig_ref = np.linalg.eigvalsh(base)
    rows = []
    for label, signed in [('plus',kappa),('minus',-kappa)]:
        lift = bare(x,y) + signed*x*y*c
        h = basis.T@lift@basis
        e = np.linalg.eigvalsh(h)
        u = propagate(h,t)
        np.testing.assert_allclose(propagate(lift,t)@basis, basis@u, atol=5e-13)
        w = u[1:4,1:4]
        probs = abs(w)**2
        test = lambda cycle: float(abs(np.vdot(cycle, w)/3)**2)
        avg_loss = float(1-np.linalg.norm(w,'fro')**2/3)
        leak = float(np.linalg.norm(u[[0,4],1:4],2)**2)
        # Earliest A→C minus C→A probability difference in powers of t.
        cubic = float(2*np.imag(np.conj(h[3,1])*(h@h)[3,1]))
        np.testing.assert_allclose(cubic, -signed*(4-signed**2)/64, atol=1e-13)
        rows.append(dict(sign=label, five_spin_zero_energies=rounded(e),
                         centered_second_moment_increment=rounded(variance_sum(e)-variance_sum(eig_ref)),
                         transition_A_to_C=rounded(probs[2,0]), transition_C_to_A=rounded(probs[0,2]),
                         as_signed_difference=rounded(probs[2,0]-probs[0,2]),
                         cubic_coefficient_of_signed_difference=rounded(cubic),
                         clockwise_partner_return=rounded(test(forward)),
                         anticlockwise_partner_return=rounded(test(forward.T)),
                         entangled_input_mean_leak_probability=rounded(avg_loss),
                         worst_input_leak_probability=rounded(leak)))
    rp, rm = rows
    np.testing.assert_allclose(rp['five_spin_zero_energies'],rm['five_spin_zero_energies'])
    np.testing.assert_allclose([rp['transition_A_to_C'],rp['clockwise_partner_return']],
                               [rm['transition_C_to_A'],rm['anticlockwise_partner_return']])
    # Test a real static calibration which need not commute with either chiral model.
    real_bias = .23*(exchange(1,3)-exchange(3,5))
    model = bare(x,y)+real_bias
    np.testing.assert_allclose(np.linalg.eigvalsh(model+kappa*c), np.linalg.eigvalsh(model-kappa*c),atol=1e-12)
    delta = cfg['max_error_of_each_singlet_energy_in_J']
    def err(values):
        return 2*np.linalg.norm(values-values.mean())*np.sqrt(5)*delta+5*delta**2
    with_chiral = np.array(rp['five_spin_zero_energies'])
    increment = .75*(x*y*kappa)**2
    total = err(eig_ref)+err(with_chiral)
    assert increment>total
    qerr = cfg['illustrative_error_per_probability']
    assert rp['clockwise_partner_return'] - qerr > 1/3
    return dict(round=2336, time=t, chiral_operator_norm=rounded(np.linalg.norm(q,2)),
                second_moment_coefficient_in_zero_spin_space=rounded(np.trace(q@q).real),
                blind_sign_with_any_real_static_ruler=True, sign_cases=rows,
                energy_error_per_line=delta, two_spectra_increment_error_bound=rounded(total),
                magnitude_interval_if_increment_centered_at_model=rounded(
                    np.sqrt(np.array([increment-total,increment+total])/.75)/abs(x*y)),
                clockwise_receipt_margin_over_separable_after_error=rounded(rp['clockwise_partner_return']-qerr-1/3),
                switched_contact_norm_upper_in_J=rounded(.75*(abs(x)+abs(y))+kappa*abs(x*y)*np.sqrt(3)/4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    opts = parser.parse_args()
    payload = (json.dumps(main(),indent=2,allow_nan=False)+'\n').encode()
    file = HERE/'results.json'
    if opts.check:
        assert file.read_bytes()==payload
    else:
        with file.open('xb') as out:
            out.write(payload)
    print('2336',hashlib.sha256(payload).hexdigest()[:12])
