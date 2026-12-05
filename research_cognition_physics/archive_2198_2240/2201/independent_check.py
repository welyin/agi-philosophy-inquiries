"""Compare two true A,B,W preparations with only locally energy-conserving end measurements."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
sys.dont_write_bytecode = True


def ready_state():
    path = STAGE / "../archive_2151_2197/2197/check.py"
    spec = importlib.util.spec_from_file_location("source2197", path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    constants = json.loads((STAGE / "../archive_2151_2197/2195/inputs.json").read_bytes())
    pa, pb, alpha, imag = constants["printed_preparation_rows"]["correlated_pi"]
    assert imag == 0 and alpha < 0
    p = np.kron([1-pa, pa], [1-pb, pb])
    a, b = p[1:3]
    x = source.minimum_branch_transfer(a,b,abs(alpha))
    u = np.arcsin(np.sqrt(x/a))
    v = -np.arcsin(np.sqrt(x/b))
    low = np.kron(np.eye(4), np.diag([-1,1,1]))
    prep = low @ source.common_pulse((v-u)/2) @ low @ source.common_pulse((u+v)/2)
    rho = prep @ np.diag(np.kron(p,[0.,1.,0.])) @ prep.T
    coh = np.array([rho[4,6],rho[5,7]])
    assert np.isclose(sum(coh),alpha)
    return rho, coh, a+b


def joined(first, second):
    # Reorder A1 B1 W1 A2 B2 W2 to (A1 B1 A2 B2) (W1 W2).
    both = np.kron(first,second).reshape(4,3,4,3,4,3,4,3)
    return both.transpose(0,2,1,3,4,6,5,7).reshape(144,144)


def left_observable(phase):
    # Measure an equatorial exchange of each pair of identical nuclei, scoring
    # equal occupations zero. Both operations commute with their respective bare energies.
    obs = np.zeros((16,16),complex)
    for before in range(16):
        a,b,c,d = [(before >> j) & 1 for j in (3,2,1,0)]
        if a != c and b != d:
            after = 8*c+4*d+2*a+b
            obs[after,before] = np.exp(1j*(c-a)*phase)
    return obs


def local_readers():
    full = np.zeros((144,144),complex)
    swap = np.eye(9).reshape(3,3,9).transpose(1,0,2).reshape(9,9)
    bare = np.kron(left_observable(0),swap)
    for energy in range(5):
        word = [3*i+energy-i for i in range(3) if 0 <= energy-i <= 2]
        d = len(word)
        for ell in range(d):
            phi = 2*np.pi*ell/d
            eig = np.zeros(9,complex)
            eig[word] = np.exp(1j*phi*np.arange(d))/np.sqrt(d)
            full += np.kron(left_observable(phi),np.outer(eig,eig.conj()))
    np.testing.assert_allclose(full,full.conj().T,atol=2e-15)
    assert max(abs(np.linalg.eigvalsh(full))) < 1+1e-12
    return bare, full


def compute():
    rho, c, active = ready_state()
    freq = json.loads((STAGE / "../archive_2151_2197/2196/inputs.json").read_bytes())["approximate_larmor_Hz"]
    spin = np.array([0, freq[1], freq[0], sum(freq)])
    energies = (spin[:,None]+spin).reshape(16)
    wnum = np.add.outer(np.arange(3),np.arange(3)).reshape(9)
    le, ri = np.repeat(energies,9), np.tile(wnum,16)
    allowed = (le[:,None]==le) & (ri[:,None]==ri)
    one_right = np.tile(np.arange(3),4)
    one_left = np.repeat(spin,3)
    local_average = (one_left[:,None]==one_left) & (one_right[:,None]==one_right)
    shifted = rho * (-1.)**(one_right[:,None]+one_right)
    np.testing.assert_allclose(shifted*local_average, rho*local_average)
    for ax in (0,1):
        np.testing.assert_allclose(np.trace(rho.reshape(4,3,4,3),axis1=ax,axis2=ax+2),
                                   np.trace(shifted.reshape(4,3,4,3),axis1=ax,axis2=ax+2))
    aligned = joined(rho,rho)*allowed
    late = joined(shifted,rho)*allowed
    difference = aligned-late
    singular = np.linalg.eigvalsh(difference)
    opt = .5+sum(abs(singular))/4
    bare, full = local_readers()
    scores = []
    for reader in (bare,full):
        assert np.max(abs(reader*(~allowed))) < 1e-14
        ev = [float(np.trace(reader@state).real) for state in (aligned,late)]
        scores.append((.5+(ev[0]-ev[1])/4,ev))
    assert np.isclose(scores[0][0], .5+np.sum(abs(c)**2))
    np.testing.assert_allclose([scores[1][0], opt], .5+np.sum(abs(c))**2)
    independently_erased = joined(rho*local_average,rho*local_average)
    np.testing.assert_allclose(independently_erased, joined(shifted*local_average,rho*local_average))
    lambda2 = active**2
    return {"one_copy_equal_prior_success":.5, "two_ready_source_denominator":1,
            "single_source_coherences_01n_10nminus1":[round(float(x),10) for x in c],
            "two_active_prior_probability":round(float(lambda2),10),
            "plain_swap_clock_success":round(scores[0][0],10),
            "plain_swap_signed_means":np.round(scores[0][1],10).tolist(),
            "optimal_local_clock_success":round(opt,10),
            "adaptive_fourier_signed_means":np.round(scores[1][1],10).tolist(),
            "conditional_two_active_optimum":round(.5+(opt-.5)/lambda2,10),
            "independent_clock_randomization_success":.5,
            "half_difference_frequency_cycle_ns":round(1e9/(2*(freq[0]-freq[1])),10)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = compute()
    if args.check:
        assert result == json.loads((HERE/"independent_results.json").read_bytes())
        print("2201 verified one-copy blindness, two-copy clock bound and local store phase reader")
    else:
        print(json.dumps(result,indent=2))
