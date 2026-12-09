"""Compact electric-flux transfer on an open strip and height sums on a 4-cell."""
import argparse
from itertools import product
import json
from math import cosh, exp, pi, sinh
from pathlib import Path
from runpy import run_path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
V = CFG["hop_strength"]
HOP = np.array([[cosh(V), sinh(V)], [sinh(V), cosh(V)]])
LEFT = np.array([1., 0.])
NUMBER = np.diag([0., 1.])


def strip(beta):
    intervals = CFG["strip_n_intervals"]
    window = CFG["strip_probe_intervals_zero_based"]
    read = CFG["strip_read_interval_zero_based"]

    # Independent angular integration on one open plaquette, then contraction of
    # plaquette characters. Adjust the cutoff and grid until the two agree.
    def angular_moments(size, cutoff):
        angle = 2*pi*np.arange(size)/size - pi
        measure = sum(np.exp(-.5*beta*(angle-2*pi*k)**2) for k in range(-cutoff,cutoff+1))
        return [np.cos(m*angle) @ measure / measure.sum() for m in range(3)]
    moment = angular_moments(1024, 2)
    np.testing.assert_allclose(moment, angular_moments(2048, 3), rtol=2e-14)
    np.testing.assert_allclose(moment, [exp(-k*k/(2*beta)) for k in range(3)], rtol=2e-14)

    def transfer(b, neighbor):
        state = LEFT.copy()
        with_number = LEFT.copy()
        for t in range(intervals):
            shift = b * (t in window)
            energy = np.array([shift**2, (1+shift)**2])
            if neighbor:
                energy = np.array([0, 1]) + shift**2
            weight = np.exp(-energy/(2*beta))
            state = weight * (HOP @ state)
            with_number = weight * (HOP @ with_number)
            if t == read:
                with_number = NUMBER @ with_number
        return np.array([LEFT @ HOP @ state, LEFT @ HOP @ with_number])

    def characters(b, neighbor):
        total = np.zeros(2)
        for history in product((0,1), repeat=intervals):
            path = (0,) + history + (0,)
            weight = np.prod([HOP[left,right] for left,right in zip(path, path[1:])])
            for t, x in enumerate(history):
                shift = b * (t in window)
                weight *= moment[x]*moment[abs(shift)] if neighbor else moment[abs(x+shift)]
            total += weight * np.array([1, history[read]])
        return total

    base, base_n = transfer(0, False)
    p0 = base_n/base
    reference = exp(-len(window)/(2*beta))
    rows = {}
    for name, b, neighbor in (("parallel",1,False),("opposite",-1,False),("adjacent",1,True)):
        z, zn = transfer(b, neighbor)
        np.testing.assert_allclose([z,zn], characters(b,neighbor), rtol=5e-14)
        w, p = z/base, zn/z
        covariance = zn/base - p0*w
        if neighbor:
            np.testing.assert_allclose(w, reference, rtol=1e-14)
            assert abs(covariance) < 2e-14
            covariance = 0.
        else:
            assert b*covariance < 0
        rows[name] = {"Wilson_with_matter": w, "right_occupation_in_probe_ratio": p,
                      "connected_occupation_Wilson": covariance, "Wilson_over_pure": w/reference}
    return {"pure_Wilson": reference, "base_partition_relative_pure_gauge": base,
            "base_right_occupation": p0, "probes": rows}


def hypercube(beta, old):
    faces, boundary = old["boundary_matrix"]()
    zero = np.zeros(len(faces), dtype=int)
    mobile = old["observables"](faces)["x_tau_matter_loop"]
    neighbor = zero.copy()
    neighbor[faces.index((1,1,2,0))] = 1   # Same x,t orientation, opposite side along y.
    cutoff = CFG["four_cell_height_cutoff"]
    partition = old["height_sum"](beta, zero, boundary, cutoff)
    gram = boundary.T @ boundary
    smooth = np.eye(24) - boundary @ np.linalg.pinv(gram, hermitian=True) @ boundary.T
    delta0 = old["defects"](beta, boundary, zero, cutoff)
    def wilson(source):
        full = old["height_sum"](beta, source, boundary, cutoff) / partition
        gaussian = exp(-.5 * (source @ smooth @ source) / beta)
        excess = old["defects"](beta, boundary, source, cutoff)
        np.testing.assert_allclose(full, gaussian*(1+excess)/(1+delta0), rtol=2e-13)
        return full
    stay, hop = cosh(V)**2, sinh(V)**2
    wm = wilson(mobile)
    base = stay + hop * wm
    p0 = hop*wm/base
    rows = {}
    for label, probe in (("parallel",mobile), ("opposite",-mobile), ("adjacent",neighbor)):
        pure, combined = wilson(probe), wilson(probe+mobile)
        z = stay*pure + hop*combined
        w = z/base
        rows[label] = {"pure_Wilson": pure, "Wilson_with_matter": w, "single_excursion_probe_Wilson": combined,
                       "right_occupation_in_probe_ratio": hop*combined/z,
                       "connected_occupation_Wilson": hop*combined/base-p0*w}
    return {"base_partition_relative_pure_gauge": base, "base_right_occupation": p0, "probes": rows}


def common_box():
    cfg = CFG["common_box"]
    count = cfg["time_intervals"]
    offsets = cfg["transverse_offsets"]
    number = count + len(offsets)
    x, y, z, tau = cfg["origin"]
    gram = np.zeros((number, number))
    for direction in (0, 3):
        shape = list(cfg["shape"])
        shape[direction] -= 1
        currents = np.zeros([number]+shape)
        for s in range(number):
            py = y if s<count else y+offsets[s-count]
            for t in ([s] if s<count else range(count)):
                if direction == 0:
                    currents[s,x,py,z,tau+t] += 1
                    currents[s,x,py,z,tau+t+1] -= 1
                else:
                    currents[s,x+1,py,z,tau+t] += 1
                    currents[s,x,py,z,tau+t] -= 1
        def laplacian(field):
            out = np.zeros_like(field)
            for axis in range(1,5):
                # A path-graph Laplacian acts in the three vertex directions.
                f, g = np.moveaxis(field, axis, 0), np.moveaxis(out, axis, 0)
                diff = f[:-1] - f[1:]
                g[:-1] += diff
                g[1:] -= diff
                # An oriented edge uses d d^T with diagonal 2 even at its two ends.
                if axis == 1+direction:
                    g[0] += f[0]
                    g[-1] += f[-1]
            return out
        solution = np.zeros_like(currents)
        residue = currents.copy()
        step = residue.copy()
        norm2 = np.sum(residue**2)
        for _ in range(300):
            applied = laplacian(step)
            alpha = norm2 / np.sum(step*applied)
            solution += alpha * step
            residue -= alpha * applied
            new_norm2 = np.sum(residue**2)
            if new_norm2 < 1.e-25:
                break
            step = residue + new_norm2/norm2 * step
            norm2 = new_norm2
        assert np.max(abs(currents-laplacian(solution))) < 1.e-13
        gram += currents.reshape(number,-1) @ solution.reshape(number,-1).T
    np.testing.assert_allclose(gram, gram.T, atol=1e-13)
    paths = np.array(list(product((0,1), repeat=count)))
    extended = np.pad(paths, ((0,0),(1,1)))
    hops = np.abs(np.diff(extended, axis=1)).sum(axis=1)
    v = cfg["hop_strength"]
    kinetic = cosh(v)**(count+1-hops) * sinh(v)**hops
    beta = cfg["beta"]
    weights = kinetic * np.exp(-np.sum((paths @ gram[:count,:count])*paths, axis=1)/(2*beta))
    total = np.sum(weights)
    marginal = (weights @ paths)/total
    rows = {}
    for i, offset in enumerate(offsets, count):
        pure = exp(-gram[i,i]/(2*beta))
        for sign in (-1, 1):
            probe = pure * np.exp(-sign*(paths @ gram[:count,i])/beta)
            w = (weights @ probe)/total
            mixed = ((weights * probe) @ paths)/total
            rows[f"y={offset},sign={sign}"] = {"Wilson_with_matter": w, "Wilson_over_pure": w/pure,
                                              "middle_connected_occupation_Wilson": mixed[count//2]-w*marginal[count//2],
                                              "mean_connected_occupation_Wilson": np.mean(mixed-w*marginal)}
    return {"mobile_first_face_self": gram[0,0], "first_second_face_overlap": gram[0,1],
            "base_partition_relative_pure_gauge": total, "middle_occupation": marginal[count//2],
            "mean_occupation": np.mean(marginal), "probes": rows}


def calculate():
    old = run_path(str(HERE / CFG["four_cell_routine"]))
    data = {str(beta): {"strip": strip(beta), "four_cell": hypercube(beta, old)} for beta in CFG["betas"]}
    data["common_4d_box_gaussian_baseline"] = common_box()
    return data


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    return float(f"{value:.10g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = clean(calculate())
    target = HERE / "independent_results.json"
    if args.check:
        assert data == json.loads(target.read_text(encoding="utf-8"))
        print("3284 independent compact electric strip and four-cell matter backreaction passed")
    else:
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
