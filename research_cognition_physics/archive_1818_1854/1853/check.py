"""Check the same seven-state exchange and the direction-resolved KG converter."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_bytes())


def close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-11, rtol=0)


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return round(float(x), 10) or 0.
    return x


def physical_basis():
    source = runpy.run_path(str(HERE / INPUT["old_source"]))
    gamma, live, field, coupling, duration, area4, area6 = source["prep"]()
    old_kg = runpy.run_path(str(HERE / INPUT["old_converter"]))
    kg = runpy.run_path(str(old_kg["HERE"] / old_kg["CFG"]["matter"]))
    m2 = float(np.linalg.eigvalsh(np.asarray(kg["MASS"], dtype=float))[0])
    close(m2, 1.)
    e = np.eye(3)
    frame = np.column_stack([e[0], (e[1]+e[2])/math.sqrt(2), (e[1]-e[2])/math.sqrt(2)])
    modes = old_kg["converter"]() @ frame
    close(modes, np.diag([1., -1j, -1j]))
    close(frame.T @ gamma @ frame, np.diag([5/9, 2/9, 2/9]))
    close(frame.T @ live @ frame, np.diag([5/9, 4/9, 0]))
    close(area6 / area4, 1.5)
    old = runpy.run_path(str(HERE / INPUT["old_insertions"]))
    cfg = old["IN"]
    spin = runpy.run_path(str(old["HERE"] / cfg["spin_code"]))
    insertions = runpy.run_path(str(old["HERE"] / cfg["pair_code"]))["embed_pairs"](spin)
    w, v = [insertions[tuple(pair)] for pair in cfg["pairs_zero_based"]]
    plus, minus = (w+v)/math.sqrt(2), (w-v)/math.sqrt(2)
    close(plus.T.conj() @ minus, 0)
    g = plus @ plus.T.conj()
    pb = (3*g - g@g)/2  # spectral projector for eigenvalues 1,2
    pd = minus @ minus.T.conj()
    for proj, rank in [(pb, 2), (pd, 1), (np.eye(5)-pb-pd, 2)]:
        close(proj @ proj, proj)
        close(np.trace(proj), rank)
    eig, vectors = np.linalg.eigh(w.T.conj() @ v)
    close(eig, [0, 1])
    lower = np.r_[vectors[:, 0], np.zeros(5)]
    tags = [np.r_[np.zeros(2), op @ lower[:2]] for op in (plus, minus)]
    close(np.array(tags) @ np.array(tags).T.conj(), np.eye(2))
    # A Hermitian six-leg Hamiltonian retaining every adjacent permutation
    # belongs to the commutant of these five concrete physical exchanges.
    codes = spin["singlet_basis"](6).reshape([2]*6+[5])
    matrix = codes.reshape(64,5)
    constraints = []
    for j in range(5):
        perm = matrix.T.conj() @ np.swapaxes(codes, j, j+1).reshape(64,5)
        constraints.append(np.kron(np.eye(5),perm)-np.kron(perm.T,np.eye(5)))
    rank = int(np.linalg.matrix_rank(np.vstack(constraints), tol=1e-9))
    assert rank == 24
    return (m2, frame, lower, tags, pb, pd, coupling, field["unitary"](coupling,duration),
            float(duration)*cfg["coupling_g"], rank)


def equilibrium(beta, gap_x, gap_y):
    x, y = math.exp(-beta*gap_x), math.exp(-beta*gap_y)
    prob = np.array([1., x, y])/(1+x+y)
    p = (9/8)*(1-prob[0])
    lam = (x-y)/(x+y)
    close(prob, [1-8*p/9, 4*p*(1+lam)/9, 4*p*(1-lam)/9])
    return x, y, prob, p, lam


def probabilities(u, frame, source_prob, lower, tags):
    def transition(a, b):
        # Trace over the outgoing source; retain a tagged boundary result.
        summed = 0.
        for j, p in enumerate(source_prob):
            out = (u @ np.kron(frame[:, j], a)).reshape(3,7)
            summed += p * np.linalg.norm(out @ b.conj())**2
        return summed
    return np.array([[transition(lower, tag),transition(tag, lower)] for tag in tags])


def main():
    m2, frame, lower, tags, pb, pd, generator, u, clock, perm_rank = physical_basis()
    h = math.sin(clock)**2
    kappa = 2*math.sqrt(m2+1)
    beta0 = math.log(5/2)/kappa
    eye = np.eye(5)
    rest = eye-pb-pd
    def gap(q):
        return 2*math.sqrt(m2+1/(1+q)**2)
    rows = []
    for q in INPUT["length_strain_tests"]:
        dx,dy = gap(q),kappa
        x,y,prob,p,lam = equilibrium(beta0, dx, dy)
        hf = frame @ np.diag([0., dx, dy]) @ frame.T
        hf7 = np.kron(hf,np.eye(7))
        candidates = []
        active_weight = 2*x+y
        # Independent root chosen solely to retain the unstrained mean shell area.
        area_preserving_gap = -math.log((2-active_weight)/2)/beta0
        for dark_gap in (dy,dx,area_preserving_gap):
            h6 = dx*pb+dy*pd+dark_gap*rest
            hb = np.zeros((7,7), dtype=complex)
            hb[2:,2:] = h6
            total = hf7+np.kron(np.eye(3),hb)
            close(total @ generator,generator @ total)
            weights = x*pb+y*pd+math.exp(-beta0*dark_gap)*rest
            close(np.trace(weights).imag, 0)
            z6 = float(np.trace(weights).real)
            sigma = np.eye(7, dtype=complex)
            sigma[2:,2:] = weights
            sigma /= 2+z6
            joint = np.kron(frame @ np.diag(prob) @ frame.T, sigma)
            close(u @ joint @ u.T.conj(),joint)
            p6 = z6/(2+z6)
            candidates.append({"dark_gap":dark_gap,"six_probability":p6,
                               "mean_radar_area_over_same_shape_four":1+.5*p6})
        close(candidates[-1]["six_probability"],.5)
        trans = probabilities(u,frame,prob,lower,tags)
        close(trans, h*prob[[[1,0],[2,0]]])
        original = probabilities(u,frame,[5/9,2/9,2/9],lower,tags)
        close(original, h*np.array([[2,5],[2,5]])/9)
        mismatch = np.diag([0,dx,dy]) - np.diag([0,kappa,kappa])
        rows.append({"q":q,"x_pair_gap":dx,"y_pair_gap":dy,
                     "best_common_gap":(dx+dy)/2,"minimum_worst_gap_error":abs(dx-dy)/2,
                     "released_work_per_old_forward_x_y_transfer":[-mismatch[1,1],-mismatch[2,2]],
                     "ground_bright_dark_probabilities":prob.tolist(),
                     "forward_reverse_ratios":[x,y],"bright_to_dark":x/y,
                     "pulse_probability_required":p,"live_clock_fraction_required":lam,
                     "two_forward_reverse_rates":trans.tolist(),"old_source_rates_with_split_contact":original.tolist(),
                     "direction_difference_in_forward_rates":trans[0,0]-trans[1,0],
                     "old_fair_excitation_deficit":prob[1:].sum()-4/9,
                     "six_probability_infimum_supremum_nonnegative_unseen_energies":[
                         active_weight/(2+active_weight),(active_weight+2)/(4+active_weight)],
                     "boundary_models":candidates})
    window = INPUT["holdout"]
    qlo = window["length_strain"]-window["length_strain_absolute_error"]
    qhi = window["length_strain"]+window["length_strain_absolute_error"]
    blo,bhi = [beta0*(1+t*window["relative_beta_error"]) for t in (-1,1)]
    # r_b-r_d=(1-exp(-beta*split))/(exp(beta*dx)+1+exp(-beta*split)).
    # Conservative interval arithmetic: never assume extrema for normalized probabilities.
    split_min = kappa-gap(qlo)
    minimum_forward_difference = h*(1-math.exp(-blo*split_min))/(
        math.exp(bhi*gap(qlo))+1+math.exp(-blo*split_min))
    observed_error = window["one_tagged_transition_probability_absolute_error"]
    separated = minimum_forward_difference-4*observed_error
    assert separated > 0
    total_weight_min = math.exp(-bhi*gap(qlo))+math.exp(-bhi*kappa)
    exc_excess_min = total_weight_min/(1+total_weight_min)-4/9
    # Two independent forward rates from the same source and a radar prep for each shape.
    close(h, math.sin(math.pi/(2*math.sqrt(2)))**2)
    energy_error = window["spectral_error_per_line_KG_units"]
    sharp = window["per_four_rate_family_failure_probability"]
    n = math.ceil(math.log(8/sharp)/(2*observed_error**2))
    return clean({"KG_energy_unit_unstrained_gap":kappa,"beta_in_inverse_KG_units":beta0,
                  "tagged_original_pulse_transfer_probability":h,
                  "six_leg_bright_dark_uncontacted_ranks":[2,1,2],
                  "dimension_full_six_leg_permutation_commutant":25-perm_rank,
                  "rows":rows,"finite_windows":{
                      "strain_interval":[qlo,qhi],"beta_interval":[blo,bhi],
                      "minimum_ideal_gap_separation":split_min,
                      "minimum_measured_gap_separation_split_candidate":split_min-2*energy_error,
                      "maximum_measured_gap_separation_common_candidate":2*energy_error,
                      "minimum_ideal_forward_difference":minimum_forward_difference,
                      "disjoint_forward_difference_margin":separated,
                      "minimum_equilibrium_excitation_excess_over_any_fair_source":exc_excess_min,
                      "independent_trials_per_setting_four_rates_Hoeffding_if_sampling_only":n}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = main()
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_bytes()) != results:
            raise AssertionError("Frozen results differ")
        print("1853 PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
