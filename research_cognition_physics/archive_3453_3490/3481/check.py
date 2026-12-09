"""Four domain wall reference spins and a quantum SU(3) link on its full Gauss sector."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I2 = np.eye(2)


def propagate(h, time):
    e, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * time * e)) @ v.conj().T


def reference(delta, g):
    # The physical flips on the full four-tag space must leave the single-front path closed.
    h = np.zeros((16, 16))
    for w in range(16):
        bits = [(w >> j) & 1 for j in range(4)]
        h[w, w] = delta * sum(bits[j] != bits[j+1] for j in range(3))
        for j in range(4):
            if (j == 0 or bits[j-1]) and (j == 3 or not bits[j+1]):
                h[w ^ (1 << j), w] = g
    path = [0, 1, 3, 7, 15]
    assert np.allclose(h, h.T) and not np.any(h[np.ix_(path, list(set(range(16))-set(path)))])
    h = h[np.ix_(path, path)]
    e, v = np.linalg.eigh(h)
    v *= np.where(v[0] < 0, -1., 1.)
    left = (v[:, 0] + v[:, 1]) / math.sqrt(2)
    right = (v[:, 0] - v[:, 1]) / math.sqrt(2)
    assert np.allclose(left[::-1], right)
    return h, left, right, e[1]-e[0]


def embed(w):
    return np.kron(w[:, None], I2)


def read_channel(iso, right, bare, time, low):
    ks = iso.reshape(5, 2, 2)
    assert np.allclose(sum(k.conj().T @ k for k in ks), I2)
    # Bell tag is a neutral witness. Stacking the vectorized Kraus operators traces all wall tags.
    j = sum(np.outer(k.ravel(), k.ravel().conj()) for k in ks) / 2
    jpt = j.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    frozen = propagate(low * bare, time)
    kr = embed(right).T @ iso
    return dict(all_high_probability_extrema=np.linalg.svd(ks[-1], compute_uv=False)[::-1]**2,
                dressed_right_probability_extrema=np.linalg.svd(kr, compute_uv=False)[::-1]**2,
                tagged_choi_purity=np.trace(j@j).real,
                tagged_choi_max_eigenvalue=np.linalg.eigvalsh(j)[-1],
                tagged_negativity=-np.minimum(np.linalg.eigvalsh(jpt), 0).sum(),
                overlap_with_static_low_tagged_output=sum(abs(np.trace(frozen.conj().T @ k))**2
                                                         for k in ks)/4)


def spectral_bound(h, source, detector):
    e, v = np.linalg.eigh(h)
    assert min(np.diff(e)) > 1e-9
    return min(1., sum(np.linalg.norm(detector.T @ col)*np.linalg.norm(col @ source)
                       for col in v.T)**2)


def diagnostics(h, w, matter, electric, exchange, shift, ref, time, wall, load):
    # Sudden opening and closing of the drive with the load left connected.
    start = embed(w) @ matter
    end = propagate(h, time) @ start
    hop = np.kron(ref - wall, I2)
    operators = [np.kron(wall, I2), hop, shift[0], shift[1]]
    def mean(vec, op):
        return np.vdot(vec, op @ vec).real
    diff = [mean(end, op)-mean(start, op) for op in operators]
    assert abs(sum(diff)) < 2e-10
    net = -diff[1]
    assert abs(net - sum(diff[j] for j in (0, 2, 3))) < 2e-10
    probs = np.sum(abs(end.reshape(5, 2))**2, axis=1)
    powers = 1j*(h @ load-load @ h)
    return dict(high=probs[-1], mismatch=probs[1:-1].sum(),
                color_octet=sum(abs(end.reshape(5, 2)[:, 1])**2),
                energy_changes_wall_flip_electric_exchange=diff, net_drive_switch_work=net,
                instantaneous_power_into_load=mean(end, powers),
                frozen_octet=abs((propagate(.5*(electric+exchange), time) @ matter)[1])**2)


def schur_check(h, hlow, hhigh, middle, g, delta):
    # Check both diagonal shifts AND the coherent bridge away from the eliminated poles.
    e, v = np.linalg.eigh(middle)
    outer = [0, 1, 8, 9]
    inner = list(range(2, 8))
    for z in [-.19, .38, 1.37]:
        d = z-delta-e
        den = d*(d*d-2*g*g)
        diag = (v*(g*g*(d*d-g*g)/den)) @ v.T
        cross = (v*(g**4/den)) @ v.T
        result = np.block([[hlow+diag, cross], [cross, hhigh+diag]])
        direct = (h[np.ix_(outer, outer)] + h[np.ix_(outer, inner)]
                  @ np.linalg.solve(z*np.eye(6)-h[np.ix_(inner, inner)], h[np.ix_(inner, outer)]))
        assert np.max(abs(result-direct)) < 1e-12


def charpoly(mat):
    # Faddeev-LeVerrier with Python integers, exactly monic in the scaled energy.
    n = len(mat)
    identity = np.eye(n, dtype=object)
    b = identity.copy()
    coefficients = [1]
    for k in range(1, n+1):
        product = mat @ b
        trace = int(np.trace(product))
        assert trace % k == 0
        coefficient = -trace // k
        coefficients.append(coefficient)
        b = product + coefficient*identity
    return coefficients


def interval_poly(coefficients, low, high):
    lo = hi = Fraction(0)
    for c in coefficients:
        ends = [lo*low, lo*high, hi*low, hi*high]
        lo, hi = min(ends)+c, max(ends)+c
    return lo, hi


def certified_bound(h):
    # For the declared rational couplings, 10 D^-1 H D has integer entries.
    # Similarity leaves the diagonal cofactors and each endpoint trace invariant.
    d = np.tile([1., math.sqrt(8)], 5)
    raw = 10*h*d[None,:]/d[:,None]
    integer = np.rint(raw).astype(int)
    assert np.allclose(raw, integer, atol=1e-12, rtol=0)
    mat = integer.astype(object)
    p = charpoly(mat)
    deriv = [(10-i)*c for i,c in enumerate(p[:-1])]
    minors = []
    for k in [0, 4]:
        sums = [0]*10
        for index in (2*k, 2*k+1):
            sub = np.delete(np.delete(mat, index, axis=0), index, axis=1)
            sums = [a+b for a,b in zip(sums, charpoly(sub))]
        minors.append(sums)
    scale = 10**12
    sqrt_scale = 10**10
    previous = None
    total = Fraction(0)
    for x in np.linalg.eigvalsh(h)*10:
        # Floating point proposes centers only. Rational signs certify ten disjoint roots.
        center = round(float(x)*scale)
        lo, hi = Fraction(center-3,scale), Fraction(center+3,scale)
        assert previous is None or previous < lo
        previous = hi
        assert interval_poly(p,lo,lo)[0]*interval_poly(p,hi,hi)[0] < 0
        den = interval_poly(deriv,lo,hi)
        assert den[0]*den[1] > 0
        upper = []
        for coeff in minors:
            num = interval_poly(coeff,lo,hi)
            upper.append(max(a/b for a in num for b in den))
        radicand = upper[0]*upper[1]*sqrt_scale**2
        total += Fraction(math.isqrt(radicand.numerator//radicand.denominator)+1,sqrt_scale)
    # Round outward; the displayed rational upper bound itself is valid.
    prob = total**2
    ceiling = -(-prob.numerator*10**7//prob.denominator)
    return ceiling / 10**7


def case(cfg, electric, exchange, delta, old):
    g = cfg["flip"]
    low, high = cfg["label_low"], cfg["label_high"]
    ref, left, right, gap = reference(delta, g)
    time = math.pi/gap
    assert np.isclose(old["transfer_time"], time, rtol=3e-11)
    rates = [np.array([high if k > cfg[which] else low for k in range(5)])
             for which in ["electric_station", "exchange_station"]]
    parts = [np.kron(np.diag(rates[0]), electric), np.kron(np.diag(rates[1]), exchange)]
    bare = electric + exchange
    load = sum(parts)
    h = np.kron(ref, I2) + load
    wall = np.diag(np.diag(ref))
    vprop = propagate(h, time)
    low_tag, high_tag = np.eye(5)[[0, 4]]
    energies, eigenstates = np.linalg.eigh(bare)
    hmid = high*electric + low*exchange
    schur_check(h, low*bare, high*bare, hmid, g, delta)
    bounds = {}
    for desc, a, b in [("bare_to_all_high", low_tag, high_tag), ("dressed_to_all_high", left, high_tag),
                       ("dressed_to_dressed", left, right)]:
        bounds[desc] = spectral_bound(h, embed(a), embed(b))
        assert np.linalg.norm(embed(b).T @ vprop @ embed(a), 2)**2 <= bounds[desc]+1e-11
    crossovers = []
    for ratio in cfg["scaled_load_over_gap"]:
        lam = ratio * gap
        channel = propagate(np.kron(ref, I2)+lam*load, time) @ embed(left)
        kr = embed(right).T @ channel @ eigenstates
        x = (high-low)*ratio*energies
        limiting = np.sin(math.pi/2*np.sqrt(1+x*x))**2/(1+x*x)
        crossovers.append(dict(lambda_over_gap=ratio, lambda_value=lam,
                               low_high_input_transfer=np.sum(abs(kr)**2, axis=0), limiting=limiting))
    stationary = np.kron(np.diag([low]*5), bare)
    perturbation = np.linalg.norm(load-stationary, 2)
    result = dict(cost=delta, time=time, unloaded_gap=gap, uniform_energy=energies,
                bare_empty_high=abs(propagate(ref,time)[-1,0])**2,
                all_time_probability_bounds=bounds,
                sufficient_load_for_error=cfg["small_load_window_error"]/(time*perturbation),
                bare_channel=read_channel(vprop@embed(low_tag), right, bare, time, low),
                loaded_dressed_channel=read_channel(vprop@embed(left), right, bare, time, low),
                bare_inputs={name: diagnostics(h, low_tag, vec, electric, exchange, parts, ref, time, wall, load)
                             for name, vec in [("two_local_singlets", I2[0]), ("lower", eigenstates[:,0]),
                                               ("upper", eigenstates[:,1])]},
                scaled_load_holdouts=crossovers)
    if delta == cfg["analytic_checks_at_wall_cost"]:
        result["bare_all_time_certified_upper"] = certified_bound(h)
        eig, vectors = np.linalg.eigh(h)
        localized = []
        for port, w in [("low_tags", low_tag), ("high_tags", high_tag)]:
            overlap = abs((embed(w) @ eigenstates).T @ vectors)**2
            ids = np.argmax(overlap, axis=1)
            localized.append(dict(energies=eig[ids], overlap_with_same_color_endpoint=overlap[[0,1],ids]))
        result["loaded_endpoint_doublets_low_tag_then_high"] = localized
        result["loaded_detunings_by_color"] = localized[1]["energies"] - localized[0]["energies"]
        reverse_parts = [np.kron(np.diag(rates[1]), electric), np.kron(np.diag(rates[0]), exchange)]
        reverse_load = sum(reverse_parts)
        result["reversed_ports_two_local_singlets"] = diagnostics(
            np.kron(ref,I2)+reverse_load, low_tag, I2[0], electric, exchange,
            reverse_parts, ref, time, wall, reverse_load)
    return result


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, list)):
        return [clean(v) for v in x]
    return float(x)


def close(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-9)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    color = json.loads((HERE/cfg["color_calibration"]).read_bytes())
    prior = json.loads((HERE/cfg["reference_calibration"]).read_bytes())["coherent_tunneling"]
    electric = color["electric_energy_per_casimir"] * np.diag([0., 3.])
    exchange = color["exchange_energy"] * np.array([[1., math.sqrt(8)], [math.sqrt(8), -1.]]) / 3
    data = clean(dict(cases=[case(cfg, electric, exchange, d, next(q for q in prior if q["cost"]==d))
                             for d in cfg["wall_costs"]]))
    dest = HERE/"results.json"
    if args.check:
        if not close(data, json.loads(dest.read_bytes())):
            raise SystemExit("3481 results mismatch")
        print("3481 check passed")
    else:
        dest.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
