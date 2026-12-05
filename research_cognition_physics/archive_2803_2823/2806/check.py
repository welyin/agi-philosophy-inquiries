"""Finite energy-history witness; two exact input zero modes checked in Fock space."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def coherent(alpha, cutoff):
    state = np.empty(cutoff, complex)
    state[0] = math.exp(-abs(alpha)**2/2)
    for k in range(1, cutoff):
        state[k] = state[k-1]*alpha/math.sqrt(k)
    return state


def test_modes(prob, sign, cfg, base):
    box = cfg["box_side"]
    rootvol = box**1.5
    omega = np.asarray(base["masses"], float)
    a = sign*1j/(2*np.sqrt(omega)*rootvol)
    nodes, weights = np.polynomial.legendre.leggauss(90)
    window = base["window"]
    t = np.mean(window) + np.diff(window)[0]*nodes/2
    weight = weights * np.exp(-1/(1-nodes**2))
    g = np.exp(1j*np.outer(omega, t)) @ weight / weight.sum()
    d = -1j*base["alpha"]*np.array([1., -1.])*g/(4*np.sqrt(omega)*rootvol)
    cutoff = cfg["fock_matrix_cutoff_for_check_only"]
    n = np.arange(cutoff)
    h = (omega[0]*n[:, None]+omega[1]*n).ravel()

    def branch(s):
        result = np.kron(*[coherent(u, cutoff) for u in a+s*d])
        return result*np.exp(1j*s*np.imag(np.vdot(a, d)))

    plus, minus = branch(1), branch(-1)
    assert abs(np.vdot(plus, plus)-1)<1e-13
    diagonal = (abs(plus)**2+abs(minus)**2)/2
    # These are two different read bases, each with two retained outcomes.
    off = (1-2*prob)*plus*minus.conj()
    energy = float(diagonal @ h)
    mean, cov = [], []
    for quadrature in [off.real, off.imag]:
        joint = np.stack(((diagonal+quadrature)/2, (diagonal-quadrature)/2))
        assert np.min(joint)>-1e-16 and abs(joint.sum()-1)<2e-14
        difference = joint[0]-joint[1]
        mean.append(float(difference.sum()))
        cov.append(float(difference@(h-energy)))
    norm = np.dot(mean, mean)
    c_witness = -np.dot(mean, cov)/(2*norm)
    c_energy = energy-np.dot(abs(a)**2, omega)
    c_weyl = float(np.dot(abs(d)**2, omega))
    assert abs(c_witness-c_weyl) < 8e-17 and abs(c_energy-c_weyl) < 8e-17
    omitted = 0.75*(abs(d[0])**2/omega[0]-abs(d[1])**2/omega[1])
    assert omitted > 0.2*c_weyl
    return dict(sign=sign, population=prob, c0_weyl=c_weyl, c0_energy=c_energy,
                c0_from_two_logged_quadratures=c_witness,
                zero_mode_excess_if_mass_mixing_omitted=omitted)


def run():
    cfg = load(HERE/"inputs.json")
    base = load(HERE/cfg["ramsey"])
    ps = [case["flag"] for case in load(HERE/cfg["cargo_records"])["cases"]]
    volume = cfg["box_side"]**3
    radius_t = (base["window"][1]-base["window"][0])/2
    c_lower = base["alpha"]**2*math.cos(2*radius_t)**2/(8*volume)
    c_upper = base["alpha"]**2*131072/8
    variance_upper = 131072*(1+1/2)/4
    vis = math.exp(-base["alpha"]**2*variance_upper/2)
    max_cov = 2*c_upper+2*math.sqrt(65536*c_upper)
    witness_error = 2e-12*max_cov+2e-10*(1+2e-12)
    assert witness_error < cfg["lower_witness_systematic_error"]
    rows = []
    for p in ps:
        magnitude = (1-2*(p+base["preparation_error"]))*vis
        negative = 2*c_lower*magnitude**2
        assert negative > 7e-9
        rows.append(dict(prob=p, magnitude_lower=magnitude, ideal_signed_gap=negative,
                         gap_after_two_protocols_errors=negative-2*cfg["lower_witness_systematic_error"]))
    return dict(c_positive_lower_all_modes=c_lower, c_upper_all_modes=c_upper,
                common_variance_upper=variance_upper, covariance_norm_upper=max_cov,
                contracted_error=witness_error, full_box_bounds=rows,
                zero_mode_checks=[test_modes(p, sign, cfg, base) for p in ps for sign in [1,-1]])


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    target=HERE/"results.json"
    if args.write:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    if args.check:
        saved=load(target)
        assert saved.keys() == result.keys()
        def close(actual, old):
            if isinstance(actual,dict):
                for key in actual: close(actual[key],old[key])
            elif isinstance(actual,list):
                for a,b in zip(actual,old): close(a,b)
            else:
                np.testing.assert_allclose(actual,old,atol=2e-16,rtol=1e-10)
        close(result,saved)
    print("2806 PASS", result["full_box_bounds"])
