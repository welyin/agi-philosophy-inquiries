"""Finite affine screen balance on the same matter histories as 2797."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
UP = HERE.parent / "2797"
spec = importlib.util.spec_from_file_location("matter_2797", UP / "check.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def screen(cell, axis, edge, steps):
    cfg = cell.cfg
    others = [j for j in range(3) if j != axis]
    endpoints = cfg["receiver_comoving_distance"]
    n = cfg["initial_pairs_per_unit_volume"]
    dust = cfg["extra_comoving_rest_energy_density_at_initial_cut"]
    rho0, _ = cell.material(np.zeros(3))
    h0 = math.sqrt((cell.k*rho0+cell.lam)/3)
    # (log a, H, u, affine, component integrals, first affine moments).
    # Component order: dust, directed cargo, target, longitudinal pressure, shear, expansion.
    def rate(v):
        logs, H, affine = v[:3], v[3:6], v[7]
        a = np.exp(logs)
        ai, volume = a[axis], np.prod(a)
        area = edge**2 * np.prod(a[others])
        rho, p = cell.material(logs)
        hprime = cell.k*((rho-sum(p))/2+p)+cell.lam-sum(H)*H
        en = np.sqrt(cell.rest_sq[:,None]+(cell.q/a)**2)
        beam_components = []
        for tag, sign in enumerate((1, -1)):
            normal_p = np.zeros(3)
            normal_p[axis] = sign*cell.q/ai
            beam_components.append(n/volume*np.dot(cell.fractions, (en[tag]-normal_p)**2/en[tag]))
        assert abs(sum(beam_components)+dust/volume-rho-p[axis]) < 2e-12
        rates = np.array([cell.k*dust/(volume*ai**2), cell.k*beam_components[0]/ai**2,
                          cell.k*beam_components[1]/ai**2, cell.k*p[axis]/ai**2,
                          0.5*((H[others[0]]-H[others[1]])/ai)**2,
                          0.5*((H[others[0]]+H[others[1]])/ai)**2])
        # d(lambda)/d(chi)=a_i^2, du/d(chi)=a_i.
        integ = area*rates*ai**2
        return np.r_[ai*H, ai*hprime, ai, ai**2, integ, affine*integ]

    state = np.r_[np.zeros(3), np.full(3, h0), np.zeros(14)]
    step = endpoints/steps
    for _ in range(steps):
        k1 = rate(state)
        k2 = rate(state+step*k1/2)
        k3 = rate(state+step*k2/2)
        k4 = rate(state+step*k3)
        state += step*(k1+2*k2+2*k3+k4)/6
    a = np.exp(state[:3])
    u, aff = state[6:8]
    weighted = aff*state[8:14] - state[14:]
    du, first, second, pressure, shear, expansion = weighted
    complete = du+first+second
    area = edge**2*np.prod(a[others])
    geometry = edge**2*(1+2*h0*aff)-area
    answer = {"clock_at_receipt": u/cfg["c0"], "affine_at_receipt": aff, "area_at_receipt": area,
              "screen_side_lengths": (edge*a[others]).tolist(),
              "major_to_minor_side": max(a[others])/min(a[others]),
              "area_endpoint_deficit": geometry, "source_dust": du, "source_first_body": first,
              "source_second_body": second, "complete_weighted_source_times_kappa": complete,
              "longitudinal_pressure_part_included_in_source": pressure,
              "integrated_shear": shear, "integrated_expansion_squared_over_two": expansion,
              "affine_identity_residual": geometry-(complete+shear-expansion)}
    assert abs(answer["affine_identity_residual"]) < 5e-10
    return answer


def study():
    d = read(HERE/"inputs.json")
    path = HERE / d["source_model"]
    cfg = read(path)
    data = read(path.parent/cfg["release"])
    trial = next(t for t in data["trials"] if t["trial"] == cfg["input_trial"])
    previous = read(HERE/d["reference_receivers"])["conditional_continuum_predictions"]
    out = {}
    for p in d["program_fractions_y"]:
        cell = old.Cell(cfg, trial, p)
        axes = {}
        for j, label in enumerate(d["axis_labels"]):
            coarse = screen(cell, j, d["initial_screen_side"], d["steps_in_comoving_distance"])
            fine = screen(cell, j, d["initial_screen_side"], 2*d["steps_in_comoving_distance"])
            for key in fine:
                np.testing.assert_allclose(fine[key], coarse[key], rtol=2e-8, atol=2e-10)
            origin = next((row for row in previous if row["p_y"]==p), None)
            if origin:
                assert abs(fine["clock_at_receipt"]-origin["xyz_arrival_time_and_redshift"][j][0])<1e-8
            axes[label] = fine
        out[str(p)] = axes
    pure = out["1.0"]
    rho, _ = cell.material(np.zeros(3))
    theta0 = math.sqrt(3*cell.k*rho)
    U, L = cfg["clock_length_window"], cfg["receiver_comoving_distance"]
    J = cfg["initial_pairs_per_unit_volume"]*cell.q**2*np.sum(1/np.sqrt(cell.rest_sq+cell.q**2))
    K = cell.k*J*math.exp(-3*theta0*U)
    A0 = d["initial_screen_side"]**2
    bounds = {"x_shear": A0*K**2*math.exp(-2*theta0*U)*L**4/24,
              "y_longitudinal_pressure": A0*cell.k*J*math.exp(-5*theta0*U)*L**2/2,
              "any_axis_dust": A0*cell.k*cfg["extra_comoving_rest_energy_density_at_initial_cut"]*
                               math.exp(-3*theta0*U)*L**2/2,
              "x_opening_ratio_minus_one": math.expm1(K*L**2/2)}
    assert pure["x"]["integrated_shear"] > bounds["x_shear"] > 0
    assert pure["y"]["longitudinal_pressure_part_included_in_source"] > bounds["y_longitudinal_pressure"] > 0
    assert pure["y"]["integrated_shear"] < 1e-24 and pure["x"]["longitudinal_pressure_part_included_in_source"] == 0
    assert pure["x"]["major_to_minor_side"]-1 > bounds["x_opening_ratio_minus_one"]
    assert min(x["source_dust"] for x in pure.values()) > bounds["any_axis_dust"] > 0
    assert d["heldout_fraction_y"] == 0.25
    for label, partner in zip(["x","y","z"], ["y","x","z"]):
        for key in ("integrated_shear", "complete_weighted_source_times_kappa", "clock_at_receipt", "major_to_minor_side"):
            assert abs(out["0.25"][label][key]-out["0.75"][partner][key]) < 1e-10
    return {"round": 2799, "status": "PASS", "strict_pure_direction_bounds": bounds,
            "area_source_normalization": "initial screen square, k(0).u=-1", "by_p_and_axis": out}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, (float,list)):
        np.testing.assert_allclose(a, b, atol=2e-12, rtol=1e-10)
    else:
        assert a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    result=study()
    target=HERE/"results.json"
    if args.check:
        compare(read(target), result)
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2799 PASS", result["strict_pure_direction_bounds"])
