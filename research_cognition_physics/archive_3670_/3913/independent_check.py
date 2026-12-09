"""Total-work fluctuations with a frequency-dependent, energy-preserving thermal swap."""
from itertools import combinations, product
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def face_modes(net, z):
    L = net["cells_per_axis"]
    modes = []
    for index in product(range(L), repeat=3):
        if index == (0, 0, 0):
            continue
        q = 2 * np.sin(np.pi * np.array(index)/L)
        x, y, a = q
        curl = np.array([[0, -a, y], [a, 0, -x], [-y, x, 0]])
        stiff = curl.T @ np.diag(1 + net["lambda"]*q**2) @ curl
        vals, vecs = np.linalg.eigh(stiff)
        for j in (1, 2):
            ratio = math.sqrt(vals[j])
            weight = z * (curl[0] @ vecs[:, j])**2 / (2*L**3*ratio)
            modes.append((net["f0_Hz"] * ratio / 1e9, weight))
    return np.array(modes).T


def extrema(A, b):
    # A full row rank. At a vertex of {A v=0, |v_i|<=1}, some
    # n-rank(A) coordinates are at a wall. Enumerate those walls.
    n = len(b)
    A = A / np.linalg.norm(A, axis=1)[:, None]
    rank = np.linalg.matrix_rank(A)
    assert rank == len(A)
    best_score, best = -math.inf, None
    for fixed in combinations(range(n), n-rank):
        free = list(i for i in range(n) if i not in fixed)
        if np.linalg.matrix_rank(A[:,free]) != rank:
            continue
        for signs in product((-1., 1.), repeat=len(fixed)):
            v = np.zeros(n)
            v[list(fixed)] = signs
            v[free] = np.linalg.solve(A[:,free], -A[:,fixed] @ signs)
            if np.max(np.abs(v)) > 1 + 1e-9:
                continue
            if b @ v > best_score:
                best_score, best = b @ v, v.copy()
    assert best is not None and np.linalg.norm(A @ best) < 1e-10
    return np.clip(best,-1,1)


def compute(d):
    net = read(d["network"])
    pulse = read(d["pulse_baseline"])
    f, u = face_modes(net,d["z"])
    assert len(f) == 430
    hf_per_K = net["Planck_Js"] * 1e9 / net["Boltzmann_J_per_K"]
    temps = net["temperatures_K"]
    occ = [1/np.expm1(hf_per_K*f/t) for t in temps]
    therm = [1+2*n for n in occ]
    w = u*np.sinc(f*pulse["pulse_width_ns"])**2
    ang = 2*np.pi*f*pulse["pulse_spacing_ns"]
    cos, sin = np.cos(ang), np.sin(ang)
    band = np.searchsorted(d["finite_band_edges_GHz"], f)
    weights = lambda a: np.bincount(band,weights=a,minlength=6)
    A = np.array([weights(w*therm[0]*cos),weights(w*therm[1]*cos),
                  weights(w*sin),weights(w*f*cos)])
    # Pair chosen only by the cold variance objective, over the entire
    # six-band retention class with the prescribed shared calibrations.
    effect = weights(2*w*f**2*therm[0]*cos)
    v = extrema(A,effect)
    patterns = [(1 + v)/2, (1 - v)/2]
    angle = d["cold_energy_fourier_angle_per_GHz"]
    runs = []
    for r in patterns:
        rmode = r[band]
        strength = 2*w*(1 + rmode*cos)
        n = occ[0]
        logchar = np.sum(strength*((n+1)*np.expm1(1j*angle*f)
                                   + n*np.expm1(-1j*angle*f)))
        char = np.exp(logchar)
        # Exact thermal work relation at the registered two temperatures.
        for n_t,T in zip(occ,temps):
            jar = np.sum(strength*((n_t+1)*np.expm1(-hf_per_K*f/T)
                                   + n_t*np.expm1(hf_per_K*f/T)))
            assert abs(jar) < 1e-12
        runs.append({
            "retention_amplitudes":r.tolist(),
            "same_sign_branch_weighted_total_work_mean_GHz":float(strength @ f),
            "cold_and_hot_variance_GHz_squared":[float(strength @ (f*f*c)) for c in therm],
            "cold_energy_char_real_imag":[float(char.real),float(char.imag)],
            "same_sign_visibility_cold_hot":[float(np.exp(-.5*strength @ c)) for c in therm],
            "opposite_sign_visibility_cold_hot":[float(np.exp(-w*(1-rmode*cos) @ c)) for c in therm],
            "two_kick_commutator_half_phase":float(np.sum(w * rmode * sin)),
        })
    keys=["same_sign_branch_weighted_total_work_mean_GHz","same_sign_visibility_cold_hot",
          "opposite_sign_visibility_cold_hot","two_kick_commutator_half_phase"]
    for key in keys:
        np.testing.assert_allclose(runs[0][key],runs[1][key],rtol=0,atol=1e-10)
    delta = abs(complex(*runs[0]["cold_energy_char_real_imag"])
                -complex(*runs[1]["cold_energy_char_real_imag"]))
    axis = (complex(*runs[0]["cold_energy_char_real_imag"])
            - complex(*runs[1]["cold_energy_char_real_imag"])).conjugate()/delta
    dz = (read(d["impedance_baseline"])["variance_halfwidth_rad2"]
          / (u @ therm[0]))
    dt = pulse["timing_halfwidth_ns"]
    phases = np.linspace(-dt,dt,41)
    scales = np.linspace(1-dz,1+dz,41)
    transform = ((occ[0]+1)*np.expm1(1j*angle*f)
                 + occ[0]*np.expm1(-1j*angle*f))
    bounds = []
    for r in patterns:
        rmode = r[band]
        projected = []
        for offset in phases:
            c = np.cos(ang+2*np.pi*f*offset)
            log_g0 = (2*w*(1+rmode*c)) @ transform
            projected.extend(np.real(axis*np.exp(scales*log_g0)))
        # Rigorous grid padding with |G|<=1 and derivative norms.
        pad = (dz/40 * (4*w @ abs(transform))
               +dt/40 * (1+dz)*(2*w*rmode*2*np.pi*f @ abs(transform)))
        bounds.append([float(min(projected)-pad),float(max(projected)+pad)])
    robust_gap = bounds[0][0]-bounds[1][1]
    assert robust_gap>0
    net_gap = robust_gap-4*angle*d["illustrative_each_total_energy_read_halfwidth_GHz"]
    assert net_gap > 0
    var_gap = runs[0]["cold_and_hot_variance_GHz_squared"][0]-runs[1]["cold_and_hot_variance_GHz_squared"][0]
    assert math.isclose(var_gap,effect @ v,rel_tol=1e-9)
    rows = read(d["Tungsten_sources"]["prior_numerical_rows"])["rows"]
    assert len(rows)==9 and all(len(row)==8 for row in rows)
    return {"source_table_rows_columns":[len(rows),len(rows[0])],
            "model_runs":runs,"equal_calibration_rank":int(np.linalg.matrix_rank(A)),
            "sharp_cold_variance_gap_GHz_squared":var_gap,"cold_char_distance":delta,
            "complex_read_projection_real_imag":[axis.real,axis.imag],
            "old_impedance_and_timing_padded_projection_ranges":bounds,
            "projection_separation_with_old_calibration_errors":robust_gap,
            "sufficient_trials_after_old_calibration_errors":math.ceil(8*math.log(20)/robust_gap**2),
            "each_energy_read_error_GHz_before_ranges_can_touch":robust_gap/(4*angle),
            "two_MHz_projection_separation":net_gap,
            "two_MHz_sufficient_trials_at_5_percent":math.ceil(8*math.log(20)/net_gap**2),
            "sufficient_trials_one_candidate_per_run_at_5_percent":math.ceil(8*math.log(20)/delta**2),
            "each_energy_read_error_GHz_for_bias_less_than_half_gap":delta/(4*angle)}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: verify(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): verify(x,y)
    else: assert math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=compute(read("independent_inputs.json"))
    if args.check:
        verify(values,read("independent_results.json"))
        print("3913 independent six-band work statistics and source coverage OK")
    else:
        print(json.dumps(values,indent=2,ensure_ascii=False))
