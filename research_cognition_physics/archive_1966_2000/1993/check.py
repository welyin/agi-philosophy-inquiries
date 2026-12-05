"""Check the local dilations, spectra, non-destructive decision and thermal receipts."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as Q
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def permute(psi, operation):
    out = np.zeros_like(psi)
    for bits in np.ndindex(psi.shape):
        out[operation(list(bits))] += psi[bits]
    return out


def cnot(psi, c, t):
    def index(bits):
        bits[t] ^= bits[c]
        return tuple(bits)
    return permute(psi, index)


def swap(psi, left, right):
    def index(bits):
        bits[left], bits[right] = bits[right], bits[left]
        return tuple(bits)
    return permute(psi, index)


def hadamard(psi, t):
    h = np.array([[1., 1.], [1., -1.]])/math.sqrt(2)
    return np.moveaxis(np.tensordot(h, psi, axes=([1],[t])), 0, t)


def reduce(psi, keep):
    drop = [i for i in range(psi.ndim) if i not in keep]
    matrix = psi.transpose([*keep, *drop]).reshape(2**len(keep), -1)
    return matrix @ matrix.conj().T


def common_source():
    psi = np.zeros((2,)*6)
    for a, b in np.ndindex(2,2):
        psi[a,b,a,b,0,0] = .5
    return psi


def calculate(data):
    n, m = data["source_uses"], data["requested_bell_pairs"]
    source_success = Q(sum(3**k * ((math.comb(n,k) >> m) << m) for k in range(n+1)), 4**n)
    src = common_source()
    classical = cnot(cnot(src, 0, 4), 1, 5)
    quantum = cnot(hadamard(swap(src, 1, 5), 1), 1, 4)
    assert np.allclose(cnot(cnot(classical,1,5),0,4), src)
    assert np.allclose(swap(hadamard(cnot(quantum,1,4),1),1,5), src)
    rhos = [reduce(psi, range(4)) for psi in (classical, quantum)]
    phi = np.array([1.,0.,0.,1.])/math.sqrt(2)
    thermal = json.loads((HERE/data["thermal_source"]).read_text(encoding="utf-8"))
    paid = [Q(data["thermal_J_B_units"][key]) for key in ("A2=0","A2=1")]
    for tag, amount in zip(("no_D_product","D_product"),paid):
        assert abs(thermal["cases"][tag]["transfer_B_common_gap_units"]-float(amount)) < 1e-10
    p0 = Q(data["initial_B_thermal_occupation"])
    out = {}
    for label, psi, rho in zip(("C","Q"),(classical,quantum),rhos):
        assert np.allclose(reduce(psi, (0,1)), np.eye(4)/4)
        assert np.allclose(reduce(psi, (2,3)), np.eye(4)/4)
        assert np.allclose(reduce(psi, (4,5)), np.eye(4)/4)
        assert np.allclose(np.linalg.eigvalsh(rho), [0.]*12 + [.25]*4)
        partial_transpose = rho.reshape(4,4,4,4).transpose(0,3,2,1).reshape(16,16)
        digits = np.diag(rho).reshape((2,)*4)
        joint = np.sum(digits, axis=(0,2))
        mixed_register = rho.copy()
        for a in range(16):
            for b in range(16):
                if (a ^ b) & 4:  # A2 is the second most-significant bit.
                    mixed_register[a,b] = 0.
        assert np.allclose(mixed_register,rho)
        if label == "Q":
            assert np.allclose(reduce(psi,(0,2)),np.outer(phi,phi))
        high = [sum(joint[i,j]*float(p0+paid[i]) for i in range(2))/joint[:,j].sum()
                for j in range(2)]
        out[label] = {
            "AB_purity": round(float(np.trace(rho@rho)),10),
            "AB_partial_transpose_trace_norm": round(float(np.abs(np.linalg.eigvalsh(partial_transpose)).sum()),10),
            "Z2_mismatch_probability": round(float(joint[1,0]+joint[0,1]),10),
            "thermal_B_final_high_given_B2_0_1": [round(float(y),12) for y in high],
            "thermal_B2_label_high_contrast": round(float(high[1]-high[0]),12)
        }
    assert np.allclose(rhos[0]@rhos[1],rhos[1]@rhos[0])
    assert np.isclose(np.trace(rhos[0]@rhos[1]),1/8)
    norm = np.abs(np.linalg.eigvalsh(rhos[0]-rhos[1])).sum()
    assert np.isclose(.5+norm/4,.75)
    k = data["discrimination_blocks"]
    click = Q(data["readout_per_bright_bit"])
    report = 1-(1-click)**data["dual_rail_repetitions"]
    return {
        "per_source_block_before_page_readout": float(source_success),
        "states": out,
        "von_Neumann_and_all_nonnegative_Renyi_bits_A_B_AB": [2,2,2],
        "mutual_information_bits": 2,
        "both_mean_B_heat_quanta": float(sum(paid)/2),
        "both_final_B_high": float(p0+sum(paid)/2),
        "one_copy_equal_prior_min_error": .25,
        "six_block_ideal_error": float(Q(1,2**(k+1))),
        "six_block_deadline_decision_error": float((1-report**2/2)**k/2),
        "example_n8_bound_on_probability_of_five_gates": float(Q(15,31))
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    payload = json.dumps(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))),
                         indent=2) + "\n"
    path = HERE/"results.json"
    if parser.parse_args().check:
        if path.read_text(encoding="utf-8") != payload:
            raise SystemExit("stored results differ")
    else:
        path.write_text(payload, encoding="utf-8")
    print("1993",hashlib.sha256(payload.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
