"""A branched static propagation clock for six whole-packet exchange terms."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def number(value):
    answer = round(float(value), 7)
    return answer if answer else 0.


def close(x, y, atol=1e-9):
    np.testing.assert_allclose(x, y, atol=atol, rtol=0)


def clock_graph(length, arms):
    n = 1 + length*arms
    lap = np.zeros((n, n))
    for edge in range(arms):
        arm = [0, *range(1 + edge*length, 1+(edge+1)*length)]
        for left, right in zip(arm, arm[1:]):
            lap[left, left] += 1
            lap[right, right] += 1
            lap[left, right] = lap[right, left] = -1
    return lap


def assemble(r, kappa, lap, coords, edges, swaps, dwell):
    n = len(lap)
    p = np.ones((3, 3))/3
    target = p + (r-dwell["baseline"])*dwell["count_slope_in_clock_units"]*np.diag(dwell["singlet_shifts"])
    lift = coords @ target @ coords.T
    weights = np.array([-2*lift[i, j] for i, j in edges])
    scalar = weights.sum()/2
    contacts = n*weights/4
    bare = kappa*np.kron(lap, np.eye(3))
    extra = np.zeros_like(bare)
    for a, (t, swap) in enumerate(zip(contacts, swaps), 1):
        tail = slice(24*a, 24*a+3)
        extra[:3, tail] = extra[tail, :3] = t*swap
    encoded = np.tile(np.eye(3), (n, 1))/math.sqrt(n)
    close(encoded.T @ extra @ encoded + scalar*np.eye(3), target)
    close(np.linalg.norm(extra, ord=2), np.linalg.norm(contacts))
    return bare+extra+scalar*np.eye(3*n), target, contacts, scalar


def evolve(spectrum, time, data):
    levels, basis = spectrum
    return basis @ (np.exp(-1j*time*levels)[:, None]*(basis.T@data))


def calculate():
    cfg = read("inputs.json")
    spec = importlib.util.spec_from_file_location("packet_2319", HERE/cfg["packet_clock_basis"])
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    dwell, holdouts = read(cfg["dwell"]), read(cfg["holdouts"])
    coords = old.helmert()
    edges, projectors = old.check_exchange(old.four_packet_code(coords), coords)
    swaps = [2*q-np.eye(3) for q in projectors]
    length = cfg["leaf_steps_per_arm"]
    assert length == 8
    for left, right in edges:
        raw = np.arange(32).reshape(4, length)
        routed = raw.copy()
        for leaf in range(length):
            routed[[left,right],leaf] = routed[[right,left],leaf]
        whole_swap = raw.copy()
        whole_swap[[left,right]] = raw[[right,left]]
        close(routed,whole_swap)
    lap = clock_graph(length,len(edges))
    n = len(lap)
    gap_ratio = np.linalg.eigvalsh(lap)[1]
    close(gap_ratio,2-2*math.cos(math.pi/17))
    encoded = np.tile(np.eye(3), (n, 1))/math.sqrt(n)
    kappa = cfg["illustrative_clock_hopping_in_Delta"]
    modes, code_modes, norms, root_chi = {}, {}, [], {}
    betas = np.arange(1,4)*math.log(1.25)
    for r in cfg["inventory_blocks"]:
        h, target, t, s = assemble(r,kappa,lap,coords,edges,swaps,dwell)
        norms.append(np.linalg.norm(t))
        e, b = modes[r] = np.linalg.eigh(h)
        code_modes[r] = np.linalg.eigh(target)
        rho = np.sum(b[:3,:]**2, axis=0)
        root_chi[r] = np.exp(-np.outer(betas,e))@rho
        # Compare the exact root resolvent against scalar elimination on one arm.
        z = (.4+.17j)*kappa
        arm = np.linalg.inv((z-s)*np.eye(length)-kappa*lap[1:9,1:9])
        diag = z-s-6*kappa-6*kappa**2*arm[0,0]-sum(t*t)*arm[-1,-1]
        signed = sum(v*f for v,f in zip(t,swaps))
        formula = np.linalg.inv(diag*np.eye(3)+2*kappa*arm[0,-1]*signed)
        exact = (b[:3,:]/(z-e))@b[:3,:].T
        close(kappa*formula,kappa*exact)
    rs = cfg["heat_bins"]
    observed = root_chi[rs[0]]*root_chi[rs[2]]/root_chi[rs[1]]**2
    ideal = np.array(holdouts["receiver_raw_three_bin_ratios"])
    angle = dwell["rank_one_phase_time"]
    hold = dwell["hold_time"]
    inv = 2*math.pi-angle
    branch = [(14,inv),(10,hold),(14,angle)]
    paths = [[(10,hold),*branch],[*branch,(10,hold)]]
    amplitudes = []
    for path in paths:
        state = encoded
        for r,t in path:
            state = evolve(modes[r],t,state)
        amplitudes.append(state[:3])
    freq = [np.vdot(a,a).real/3 for a in amplitudes]
    measured = np.trace(amplitudes[0].conj().T @ amplitudes[1])/(3*math.sqrt(freq[0]*freq[1]))
    target_overlap = complex(*holdouts["receiver_order_overlap"])
    ideal_paths = []
    for path in paths:
        state = np.eye(3)
        for r,t in path:
            state = evolve(code_modes[r],t,state)
        ideal_paths.append(state)
    close(np.trace(ideal_paths[0].conj().T@ideal_paths[1])/3,target_overlap)
    # Downfolding bounds uniform over five inventory sectors, including arbitrary partners.
    v = max(norms)
    gap = cfg["certified_clock_hopping_in_Delta"]*gap_ratio
    tilt = 2*v/(gap-2*v)
    energy_error = v*v/(gap-2*v)
    p_low = (math.sqrt(1-tilt**2)/math.sqrt(n)-tilt)**2
    p_high = (1/math.sqrt(n)+tilt)**2
    # Bound the exponential excited-state contribution conservatively without underflow.
    assert betas[0]*(gap-2*v) > 40
    zlo = n*p_low
    zhi = n*p_high*math.exp(betas[-1]*energy_error)+n*(n-1)*math.exp(-40)
    ratio = (zhi/zlo)**2
    evolution = 2*tilt*(len(paths[0])+v*sum(t for _,t in paths[0]))
    rel = math.sqrt(n)*evolution
    overlap_error = 4*rel
    assert ideal.min()/ratio > 1.01 and overlap_error < abs(target_overlap.imag)/2
    # One common commutant of the two target operators is scalar.
    vec = lambda a: np.kron(np.eye(3),a)-np.kron(a.T,np.eye(3))
    bmat = np.diag(dwell["singlet_shifts"])
    assert np.linalg.matrix_rank(np.vstack([vec(bmat),vec(np.ones((3,3))/3)]),tol=1e-9)==8
    return {
        "round":2320,"clock_sites":n,"load_ready_uniform_history_return_page_probability":number(1/n),
        "one_body_clock_gap_over_hopping":number(gap_ratio),"largest_chord_operator_norm":number(v),
        "small_hopping_example": {"hopping":kappa,"root_page_ratio_10_12_14":list(map(number,observed)),
            "order_path_return_probabilities":list(map(number,freq)),
            "conditional_order_overlap":[number(measured.real),number(measured.imag)]},
        "finite_certified_setting": {"hopping":cfg["certified_clock_hopping_in_Delta"],
            "max_low_energy_error":number(energy_error),"max_projection_norm_error":float(f"{tilt:.5g}"),
            "max_curvature_multiplicative_factor":number(ratio),"first_root_curvature_lower_bound":number(ideal.min()/ratio),
            "max_overlap_complex_error":number(overlap_error),
            "each_order_path_true_root_probability_lower_bound":number((1-rel)**2/n)},
        "root_bath_logical_commutant_dimension":1,"unconditional_load_and_run_frequency":None,
        "experimental":False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    output = (json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    path = HERE/"results.json"
    if parser.parse_args().check:
        if output!=path.read_bytes():
            raise SystemExit("2320 data mismatch")
    else:
        with path.open("xb") as dest:
            dest.write(output)
    print("2320",hashlib.sha256(output).hexdigest()[:12])
