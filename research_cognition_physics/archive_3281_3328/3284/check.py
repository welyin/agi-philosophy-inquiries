"""Annealed mobile charge and fixed spectator pair in an open compact Villain box."""
import argparse
import importlib.util
import json
from itertools import combinations
from math import exp, expm1, log1p, pi, prod
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def squared_current_basis(box, anchor, intervals):
    """Each row is the boundary of one oriented x,t face in the inverse edge metric."""
    ax, ay, az, at = box.axes
    x, y, z, tau = anchor
    # All edges along x and t respectively. The uniform zero mode has zero weight.
    weight = np.sqrt(box.green) * ay.site[y][None, :, None, None] * az.site[z][None, None, :, None]
    rows = []
    for time in range(tau, tau + intervals):
        along_x = weight * ax.edge[x][:, None, None, None] * at.difference(time, 1)
        along_t = -weight * ax.difference(x, 1)[:, None, None, None] * at.edge[time]
        rows.append(np.concatenate((along_x.ravel(), along_t.ravel())))
    return np.array(rows)


def normalized(weights):
    return weights / weights.sum()


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    spec = importlib.util.spec_from_file_location("open_villain_3282", HERE / cfg["green_function_code"])
    green = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(green)
    counts, anchor = cfg["box_vertex_counts_xyzt"], cfg["origin_xyzt"]
    intervals, beta = cfg["intervals"], cfg["beta"]
    box = green.Box(counts)
    basis = squared_current_basis(box, anchor, intervals)
    gram = basis @ basis.T
    np.testing.assert_allclose(gram.sum(), box.rectangle_norm(box.rectangle_kernels(anchor), anchor, 1, intervals))
    histories = ((np.arange(1 << intervals)[:, None] >> np.arange(intervals)) & 1)
    switches = np.abs(np.diff(histories, axis=1, prepend=0, append=0)).sum(axis=1)
    v = cfg["dimensionless_hopping"]
    # The common cosh(v)^(T+1) factor cancels in the normalized experiment.
    bare = np.tanh(v)**switches
    np.testing.assert_allclose(bare.sum()*np.cosh(v)**(intervals+1), np.cosh((intervals+1)*v))
    action = np.sum((histories @ gram) * histories, axis=1)/(2*beta)
    weights = bare * np.exp(-action)
    distribution = normalized(weights)
    occupation = histories.mean(axis=1)
    base = distribution @ occupation
    three_cells = sum(prod(n - (i in dirs) for i,n in enumerate(counts)) for dirs in combinations(range(4),3))
    q = exp(-2*pi**2*beta/16)
    odds = expm1(three_cells*log1p(2*q/(1-q**3)))
    eps = 2*odds/(1+odds)
    # Transfer the same currents (including a probe) to the finite orbital ring.
    # Their face representatives have squared norm at most 2T on disjoint strips.
    faces = sum(prod(n - (i in dirs) for i,n in enumerate(counts)) for dirs in combinations(range(4),2))
    cutoff = 2*pi
    decay = 2*beta/pi**2
    tail = 2*exp(beta*pi*pi/2-decay*cutoff**2)/(-expm1(-decay*((cutoff+2*pi)**2-cutoff**2)))
    c = beta*cutoff**4/(24*cfg["auxiliary_ring_size"]**2)
    oscillation = faces*(c + log1p(tail*exp(-c))-log1p(-tail))
    ring_eps = eps + expm1(oscillation)*exp(intervals/beta)
    rows = {}
    for offset in cfg["transverse_offsets"]:
        moved = anchor.copy()
        moved[1] += offset
        probe = squared_current_basis(box, moved, intervals).sum(axis=0)
        norm = probe @ probe
        np.testing.assert_allclose(norm, box.rectangle_norm(box.rectangle_kernels(moved), moved, 1, intervals))
        cross = histories @ (basis @ probe)
        by_sign = {}
        for sign in (-1, 1):
            reweight = np.exp(-(norm+2*sign*cross)/(2*beta))
            ratio = distribution @ reweight
            with_source = normalized(weights*reweight) @ occupation
            bare_probe = exp(-norm/(2*beta))
            # A stable difference of log action with and without the mobile material.
            shifted_action = -np.log1p(distribution @ np.expm1(-sign*cross/beta))
            np.testing.assert_allclose(shifted_action,-np.log(ratio/bare_probe),atol=4e-16)
            covariance = distribution @ ((occupation-base)*(reweight-ratio))
            np.testing.assert_allclose(covariance,(with_source-base)*ratio,atol=4e-16)
            by_sign[str(sign)] = {"probe_ratio":ratio,"empty_probe":bare_probe,
                                  "excess_minus_log_probe":shifted_action,
                                  "occupation_with_probe":with_source,"occupation_shift":with_source-base,
                                  "unnormalized_connected_insertion":covariance}
        assert by_sign["1"]["occupation_shift"]*by_sign["-1"]["occupation_shift"] < 0
        assert all(abs(s["occupation_shift"]) > 4*ring_eps/(1-ring_eps) for s in by_sign.values())
        rows[str(offset)] = by_sign
    return {"three_cells":three_cells,"relative_single_current_error_bound":eps,
            "finite_ring_bound":{"faces":faces,"orbitals_per_face":cfg["auxiliary_ring_size"],
                "relative_current_error":ring_eps,
                "occupation_shift_absolute_error":4*ring_eps/(1-ring_eps),
                "excess_log_probe_absolute_error":-3*log1p(-ring_eps)},
            "absolute_occupation_shift_error_bound":4*eps/(1-eps),
            "absolute_excess_log_probe_error_bound":-3*log1p(-eps),
            "conditional_mean_occupation":base,"gaussian_mean_number_of_switches":distribution @ switches,
            "gauge_to_free_mobile_return_ratio":weights.sum()/bare.sum(),"probes":rows}


def compare(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        if isinstance(value,dict):
            compare(value,expected[name])
        else:
            np.testing.assert_allclose(value,expected[name],rtol=1e-9,atol=1e-33)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = calculate()
    out = HERE / "results.json"
    if parser.parse_args().check:
        compare(result,json.loads(out.read_bytes()))
        print("3284 annealed matter and spectator insertion checked")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
