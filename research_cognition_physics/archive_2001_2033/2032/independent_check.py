"""What a measured memory entropy entails for a physical reset and a new receiver."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
H = 6.62607015e-34
KB = 1.380649e-23
F_MEMORY = 7.913e9
F_QUBIT = 7.088e9


def entropy(weights):
    return -sum(x*math.log(x) for x in weights if x > 0)


def geometric_entropy(mean):
    if mean <= 0:
        return 0.
    return math.log1p(mean) + mean*math.log1p(1/mean)


def invert_increasing(fun, target, low, high):
    assert fun(low) <= target <= fun(high)
    for _ in range(100):
        mid = (low+high)/2
        if fun(mid) < target:
            low = mid
        else:
            high = mid
    return (low+high)/2


def threshold(eps, mean_bound):
    # Here epsilon is the tail beyond the two largest eigenvalues. The
    # minimum mean number is attained when the eigenvalues descend with n.
    if eps == 0:
        return math.log(2)
    assert mean_bound > 2*eps
    def mean(q):
        return (1-eps)*q/(1+q) + eps*(2+q/(1-q))
    q = invert_increasing(mean, mean_bound, 0., 1-1e-12)
    p = q/(1+q)
    head = [(1-eps)*(1-p), (1-eps)*p]
    assert head[1] >= eps*(1-q) - 1e-12
    assert (1-eps)*q*q > eps*(1-q*q)  # Strictly positive tail derivative at the reported roots.
    upper = entropy([eps,1-eps]) + (1-eps)*entropy([p,1-p]) + eps*geometric_entropy(q/(1-q))
    # A separate Gibbs upper bound for every distribution of the same tail and mean.
    analytic = (entropy([eps,1-eps]) + (1-eps)*math.log1p(q)
                + eps*math.log(q*q/(1-q)) - mean_bound*math.log(q))
    np.testing.assert_allclose(upper, analytic, atol=2e-13, rtol=0)
    return upper


def tidy(x):
    return round(float(x), 9)


def calculate():
    # Cottet et al., main text and SI 3.3, 6: hf/(k_B T), nats, kelvin.
    def bath_mean(t):
        return 1/math.expm1(H*F_MEMORY/(KB*t))
    windows = {"coherent_qubit":[.95,1,1.05],"mixed_qubit":[1.1,1.2,1.3]}
    table = {}
    for key, values in windows.items():
        numbers = [invert_increasing(geometric_entropy,s,0,10) for s in values]
        for m, s in zip(numbers,values):
            ratio = m/(1+m)
            geometric = (1-ratio)*ratio**np.arange(250)
            np.testing.assert_allclose([geometric.sum(), np.arange(250) @ geometric, entropy(geometric)],
                                       [1,m,s], rtol=0, atol=3e-13)
        central = numbers[1]-bath_mean(.072)
        lower = numbers[0]-bath_mean(.085)
        assert lower > 0
        table[key] = {
            "minimum_initial_mean_photons_low_central_high":list(map(tidy,numbers)),
            "conditional_net_emitted_photons_lower_central":tidy(central),
            "conditional_net_emitted_photons_lower_one_width_rectangle":tidy(lower),
            "same_bound_in_qubit_quanta_if_harmonic":tidy(lower*F_MEMORY/F_QUBIT),
            "thermal_entropy_decrease_bound_in_photon_energies_at_central_T":
                tidy(KB*.072/(H*F_MEMORY)*(values[1]-geometric_entropy(bath_mean(.072)))),
            "min_vacuum_failure_one_pure_qubit_at_certified_mean_at_most_two":
                [tidy(invert_increasing(lambda e: threshold(e,2),s,0,.17)) for s in values]}

    b = invert_increasing(lambda x: -entropy([x]+[(1-x)/3]*3),-1.2,.25,1.)
    a = (1-b)/3
    # Test exact resonance with one unexcited recipient of the same gap:
    # swap |1,0> and |0,1>, preserve all other words.
    recipient = np.eye(16)
    recipient[[1,2]] = recipient[[2,1]]
    energy = np.diag([n+k for n in range(8) for k in (0,1)])
    np.testing.assert_array_equal(recipient @ energy,energy @ recipient)
    samples = []
    for occupied in [(1,5,6),(2,3,7)]:
        diag = np.zeros(8)
        diag[0] = b
        diag[list(occupied)] = a
        original = np.kron(diag,[1,0])
        out = np.diag(recipient @ np.diag(original) @ recipient.T)
        samples.append([entropy(diag),np.arange(8) @ diag,diag[0],out[:2].sum(),out[1]])
    np.testing.assert_allclose(samples[0][:3],samples[1][:3],rtol=0,atol=3e-13)
    np.testing.assert_allclose([samples[0][3]-samples[1][3],samples[0][4],samples[1][4]],[a,a,0])
    assert 1.8550 < samples[0][1] < 1.8551
    assert samples[0][3] <= sum(sorted([a,a,a,b])[-2:]) + 1e-13
    return {
        "bath_mean_for_T_59_72_85_mK":list(map(tidy,[bath_mean(t) for t in (.059,.072,.085)])),
        "P1_at_72mK_derived_from_same_spectroscopy":
            tidy(bath_mean(.072)/(1+bath_mean(.072))**2),
        "conditional_resets":table,
        "two_isoentropic_equal_energy_states_rows_S_mean_p0_reset_joint_charge":
            [list(map(tidy,row)) for row in samples]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(),indent=2)+"\n").encode("utf8")
    location = HERE/"independent_results.json"
    if args.check:
        if location.read_bytes() != payload:
            raise SystemExit("2032 independent result differs")
    else:
        location.write_bytes(payload)
    print("2032 independent",hashlib.sha256(payload).hexdigest()[:12])
