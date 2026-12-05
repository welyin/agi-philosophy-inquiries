"""One physical spin-pair heat contact and a sharp joint-word bound on the same nine spins."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LENGTH = 9
SIGN_WORD = int("101010101", 2)


def exchange(word, a, b):
    if ((word >> a) ^ (word >> b)) & 1:
        return word ^ (1 << a) ^ (1 << b)
    return word


def components():
    words = [w for w in range(2**LENGTH) if w.bit_count() == 5]
    raised = [w for w in range(2**LENGTH) if w.bit_count() == 6]
    ladder = np.array([[int(low & high == low) for low in words] for high in raised], float)
    _, singular, basis = np.linalg.svd(ladder, full_matrices=True)
    null = basis[np.count_nonzero(singular > 1.e-9):]
    unit = np.eye(len(words))[:,words.index(SIGN_WORD)]
    projection = null.T @ (null @ unit)
    swapped = [words.index(exchange(w, 1, 4)) for w in words]
    minus = (projection - projection[swapped])/2
    return words, unit, projection, minus, swapped


def enumerate_heat(spin, words, swapped):
    bath_high, supply_high = 1/4, 2/3
    sine, cosine = np.sin(np.pi/3), np.cos(np.pi/3)
    plus = (spin + spin[swapped])/2
    minus = spin - plus
    total, word_rate = np.zeros(3), np.zeros(3)
    for supply in (0,1):
        for bath in (0,1):
            prior = (supply_high if supply else 1-supply_high)*(bath_high if bath else 1-bath_high)
            branches = [(supply,bath,spin)]
            if supply != bath:
                branches = [(supply,bath,plus+cosine*minus), (bath,supply,-1j*sine*minus)]
            for supply_after,bath_after,amplitude in branches:
                assert supply+bath == supply_after+bath_after
                pos = 1 + bath_after-bath
                total[pos] += prior*np.vdot(amplitude,amplitude).real
                word_rate[pos] += prior*abs(amplitude[words.index(SIGN_WORD)])**2
    assert np.isclose(sum(total), 1)
    return total, word_rate


def evaluate():
    words, unit, u, v_s, swapped = components()
    a, b = u@u, v_s@v_s
    assert abs(a-1/3)<1.e-13 and abs(b-.2)<1.e-13
    e1 = u/np.sqrt(a)
    e2 = (v_s-b/a*u)/np.sqrt(b*(1-b/a))
    rows = []
    for x in (0., .1, 16/81, .2, .25, 1/3):
        r = 1. if abs(x-a)<1.e-14 else x/a
        spin = np.sqrt(r)*e1 + np.sqrt(1-r)*e2
        assert np.allclose([spin@spin, abs(unit@spin)**2], [1,x], atol=2.e-13)
        ceiling = (b/a*np.sqrt(x)+np.sqrt(b*(1-b/a))*np.sqrt(1-r))**2
        total, joint = enumerate_heat(spin,words,swapped)
        assert np.allclose(joint[[0,2]], np.array([1/16,3/8])*ceiling, atol=2.e-13)
        rows.append({"unprobed_word":round(x,10), "max_joint_spin_factor":round(ceiling,10),
                     "signed_heat_probabilities_minus_zero_plus":np.round(total,10).tolist(),
                     "joint_heat_and_word_minus_zero_plus":np.round(joint,10).tolist()})
    # Construct amplitudes from the 3-site Clebsch-Gordan tensor recursively.
    one = np.zeros((8,2))
    one[[3,5,6],1] = np.array([-1,2,-1])/np.sqrt(6)
    one[:,0] = -one[::-1,1]
    compiled = []
    for word in words:
        leaves = [(word>>(3*i)) & 7 for i in range(3)]
        amplitude = 0.
        for parent in (3,5,6):
            amplitude += one[parent,1]*np.prod([one[w,(parent>>i)&1] for i,w in enumerate(leaves)])
        compiled.append(amplitude)
    spin = np.array(compiled,dtype=complex)
    actual = []
    for sites, angle in ((None,0),((0,4),np.pi/4),((1,4),np.pi/12)):
        if sites:
            index = [words.index(exchange(w,*sites)) for w in words]
            spin = np.cos(angle)*spin-1j*np.sin(angle)*spin[index]
        total, joint = enumerate_heat(spin,words,swapped)
        actual.append({"pulse_sites":sites, "undisturbed_complete_word":round(float(abs(unit@spin)**2),12),
                       "heat_minus_zero_plus":np.round(total,12).tolist(),
                       "joint_heat_and_word_minus_zero_plus":np.round(joint,12).tolist()})
    assert actual[-1]["undisturbed_complete_word"] > .2
    # Lower by the nine actual one-site spin operators; do not assume the flip identity.
    low = [w for w in range(2**LENGTH) if w.bit_count()==4]
    jminus = np.array([[int(l & h == l) for h in words] for l in low])
    lower_state = jminus@spin
    down_order = [low.index((2**LENGTH-1)^w) for w in words]
    down = lower_state[down_order]
    np.testing.assert_allclose(down,spin,atol=1.e-13)
    target = np.array([[1+.3j,.4j],[-.35j,.6-.5j]])
    target /= np.linalg.norm(target)
    recovered = np.zeros((4,4),complex)
    # Distinguishing singlet/triplet suits an even finer hidden instrument.
    singlet = (spin-spin[swapped])/2
    down_singlet = (down-down[swapped])/2
    for contact, down_contact in ((spin-singlet, down-down_singlet), (singlet, down_singlet)):
        for i, word in enumerate(words):
            # The spin-flipped output at the complementary word carries the 2m+1
            # rotation phase (-1)^m=+1 here. Correct the known phase for general m.
            down_amplitude = down_contact[i]
            out = np.diag([contact[i],down_amplitude]) @ target
            recovered += np.outer(out.flatten(),out.flatten().conj())
    assert np.allclose(recovered,np.outer(target.flatten(),target.flatten().conj()))
    return {"upper_curve_saturation": rows, "same_nine_leaf_exchange_program":actual,
            "spinless_bath_beta_gap":"log(3)",
            "heat_sign_ratio_on_same_spin_outcome":6, "partner_density_verified":True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    payload=(json.dumps(evaluate(),indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if parser.parse_args().check:
        if payload != dest.read_bytes():
            raise SystemExit("2274 heat/record recomputation differs")
    else:
        dest.write_bytes(payload)
    print(sha256(payload).hexdigest()[:12])
