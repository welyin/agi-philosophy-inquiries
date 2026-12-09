"""Independent Coulomb-chain thresholds and scalar Floquet tests, in frequency kHz."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


FILE = Path(__file__).with_name("independent_results.json")


def laplacian(positions):
    delta = positions[:, None] - positions
    np.fill_diagonal(delta, np.inf)
    weights = np.abs(delta) ** -3
    return np.diag(weights.sum(axis=1)) - weights


def crystal(count):
    positions = np.linspace(-1.3, 1.3, count) * (count / 3) ** 0.6
    for _ in range(70):
        matrix = laplacian(positions)
        residual = positions - matrix @ positions
        if np.linalg.norm(residual, np.inf) < 5e-13:
            break
        step = np.linalg.solve(np.eye(count) + 2*matrix, residual)
        scale = 1.0
        while np.min(np.diff(positions - scale*step)) < 0:
            scale /= 2
        positions -= scale * step
    assert np.linalg.norm(positions - laplacian(positions) @ positions, np.inf) < 1e-11
    eigenvalues, modes = np.linalg.eigh(laplacian(positions))
    soft_mode = modes[:, -1]
    if soft_mode[count//2] < 0:
        soft_mode = -soft_mode
    return float(eigenvalues[-1]), positions, soft_mode


def char_a(beta, q, order):
    # Floquet ansatz sum_n u_n exp[i(2n+beta)t], first band.
    n = np.arange(-order, order+1)
    mat = np.diag((2*n + beta)**2)
    mat += q*(np.eye(len(n), k=1) + np.eye(len(n), k=-1))
    return float(np.linalg.eigvalsh(mat)[0])


def bisect(f, lower, upper):
    fl, fu = f(lower), f(upper)
    assert fl * fu < 0
    for _ in range(45):
        mid = (lower + upper)/2
        if f(mid)*fl > 0:
            lower = mid
        else:
            upper = mid
    return (lower + upper)/2


def forecast(x, y, z, rf, static, order=4):
    bz = 2*z/rf
    def trace(q):
        return char_a(2*x/rf, q, order) + char_a(2*y/rf, q, order) + bz*bz
    q = bisect(trace, .10, .20)
    edge = char_a(0., q, order)
    def remaining(beta):
        return char_a(beta,q,order) - edge - bz*bz*static
    beta = bisect(remaining, .01, .25)
    return q, (beta/bz)**2, beta*rf/2


def evaluate():
    published = [(2.4251,.0004),(4.1967,.0006),(6.3007,.0016)]
    static = [crystal(n)[0] for n in (3,4,5)]
    correction = published[0][0]/static[0]
    repeated = []
    for base, (reading,error) in zip(static,published):
        pred = base * correction
        repeated.append({
            "coulomb_threshold":base, "observed_alpha":reading, "printed_width":error,
            "profile_read_minus_pred":reading-pred,
            "transfer_from_three":pred, "transfer_source_width":base*published[0][1]/static[0],
            "constant_additive_shift_from_three":base+published[0][0]-static[0],
        })
    rf, x, y, z = 16900.,864.,844.,303.
    q, a, f = forecast(x,y,z,rf,static[-1])
    higher = forecast(x,y,z,rf,static[-1],6)
    assert abs(a-higher[1]) < 2e-9
    # Rounded print sensitivity only, not a statement about unreported trap errors.
    box = [forecast(x+dx,y+dy,z+dz,rf+dr,static[-1])[1]
           for dx,dy,dz,dr in itertools.product((-.5,.5),(-.5,.5),(-.5,.5),(-50.,50.))]
    crystal16 = crystal(16)[0]
    ca_radial = 1394.1
    return {
        "paper_Yb171": "https://doi.org/10.1038/s41534-023-00741-5",
        "three_fits_source": "https://arxiv.org/pdf/2206.00490, Fig. 3 and Ion-number dependence; conservative published five-ion width .0016",
        "N_3_4_5": repeated,
        "five_independent_typical_COM_kHz_xyz_and_RF_kHz":[x,y,z,rf],
        "five_COM_only_exact_ideal_q_abs":q, "five_COM_only_ideal_alpha":a,
        "five_grid_four_six_difference":abs(a-higher[1]),
        "five_corners_rounding_sensitivity_not_guaranteed_interval":[min(box),max(box)],
        "five_predicted_nu_yc_typical_kHz":f,
        "five_read_minus_predict_alpha":published[2][0]-a,
        "five_pp_read_minus_predict_alpha":published[2][0]-static[-1],
        "Ca40_16_separate_source":"https://doi.org/10.1038/ncomms3290",
        "Ca40_16_critical_alpha_pp":crystal16,
        "Ca40_radial_and_reported_boundary_kHz":[1394.1,201.7],
        "Ca40_16_pred_axial_kHz":ca_radial/np.sqrt(crystal16),
        "Ca40_reported_minus_pred_kHz":201.7-ca_radial/np.sqrt(crystal16),
    }


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a, (int,float)):
        return bool(np.isclose(a,b,atol=2e-9,rtol=2e-9))
    return a == b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument("--write", action="store_true")
    op.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    if args.write:
        FILE.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    elif not close(result,json.loads(FILE.read_text(encoding="utf-8"))):
        raise SystemExit("3036 independent mismatch")
    print("3036 independent checks passed")
