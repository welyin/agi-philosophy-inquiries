"""One exchange template and one resonant neutral heat cell, in units Delta=hbar=1."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def evolve(h, duration):
    w, u = np.linalg.eigh(h)
    return (u * np.exp(-1j * duration * w)) @ u.conj().T


def rounded(x):
    return round(float(x), 10)


def verify_matrix(t, periods):
    i3, i9, i27 = np.eye(3), np.eye(9), np.eye(27)
    singlet = i3.flatten() / math.sqrt(3)
    p = np.outer(singlet, singlet)
    q = i9 - p
    pc = np.kron(p, i3)
    swap = i27.reshape(3, 3, 3, 27).swapaxes(0, 2).reshape(27, 27)
    t_up = (i27 - pc) @ swap @ pc
    strength = math.sqrt(8 / 9)
    bright = t_up @ t_up.T / strength**2
    assert np.allclose(pc @ swap @ pc, pc/3)
    assert np.allclose(t_up.T @ t_up, strength**2*pc)
    assert np.allclose(np.einsum("iaja->ij", bright.reshape(9,3,9,3))/3, q/8)
    lower = np.array([[0,1],[0,0]])
    h0 = np.kron(i27-pc, np.eye(2)) + np.kron(i27, lower.T@lower)
    drive = np.kron(swap, lower + lower.T)
    resonance = np.kron(t_up, lower) + np.kron(t_up.T, lower.T)
    angle = math.pi / (2*strength)
    ideal = evolve(resonance, angle)
    duration = 2*math.pi*periods
    actual = evolve(h0 + angle/duration*drive, duration)
    pulse_defect = np.linalg.norm(actual-ideal, 2)
    bound = 6*(angle/duration)*angle*(1+strength)
    assert pulse_defect < bound
    unitary = ideal.reshape(9,3,2,9,3,2)
    kraus = [math.sqrt(weight/3)*unitary[:,b,f,:,a,e] for a in range(3)
             for b in range(3) for e,weight in enumerate([1-t,t]) for f in range(2)]
    assert np.allclose(sum(k.conj().T@k for k in kraus), i9)
    assert np.allclose(sum(k.conj().T@p@k for k in kraus), (1-t)*p+(1-t)*q/8)
    pstar = (1-t)/(1+7*t)
    fixed = pstar*p+(1-pstar)*q/8
    assert np.allclose(sum(k@fixed@k.conj().T for k in kraus), fixed)
    # Column-vectorization: row pair (out ket,out bra), column pair (in ket,in bra).
    chan = sum(np.kron(k.conj(),k) for k in kraus)
    replace = np.outer(p.flatten(order="F"),i9.flatten(order="F"))
    c = min(t,1-t)*(1-t)/8
    diff = (chan@chan - c*replace).reshape(9,9,9,9, order="F")
    choi = diff.transpose(0,2,1,3).reshape(81,81)
    assert np.linalg.eigvalsh(choi).min() > -1e-12
    return {"actual_54d_unitary_distance_at_demo_M": rounded(pulse_defect),
            "analytic_bound_at_demo_M": rounded(bound), "resonant_bright_rank": int(round(np.trace(bright))),
            "two_contact_choi_positive_at_certified_weight": True}


def run():
    cfg = load("inputs.json")
    t = cfg["excited_fraction"][0]/cfg["excited_fraction"][1]
    roots = load(cfg["previous_source"])["one_specified_tree_orientation_rate"]
    heat = load(cfg["previous_heat"])
    assert heat["examples"][0]["true_on_success"] == "2/7" and roots == 3/8
    old = load(cfg["previous_recoil"])["conditional_rows"][-1]["channels"]
    assert abs(old["singlet"][2]-8/9)<1e-9 and old["octet"][2]==0
    v = math.sqrt(8/9)
    p = (1-t)/(1+7*t)
    contraction = 1-t-(1-t)/8
    weight = min(t,1-t)*(1-t)/8
    periods = cfg["free_periods_per_pulse"]
    g = 1/(4*periods*v)
    eps = 6*g*math.pi/(2*v)*(1+v)
    n, count = cfg["population_contacts"], cfg["partner_contacts"]
    pop_err = max(p,1-p)*contraction**n+eps*(1-contraction**n)/(1-contraction)
    ideal_err = (1-weight)**(count//2)
    joint_err = ideal_err+2*eps*(1-ideal_err)/weight
    cap = (1-(1-roots)**cfg["template_tree_attempt_cap"])*(1-8**(-cfg["thermal_triplet_cap"]))
    return {"round": 2062, "matrix_checks": verify_matrix(t,cfg["matrix_comparison_periods"]),
            "singlet_equilibrium":rounded(p),"inverse_temperature_times_gap":rounded(math.log((1-t)/t)),
            "population_contraction":rounded(contraction),"two_contact_reset_weight":rounded(weight),
            "recoil_equilibrium":rounded(p*8/9),"matching_equilibrium":rounded((1+3*p)/4),
            "same_hot_flag_all_contacts_recoil_from_pure_singlet":rounded((1-t)*8/9),
            "g_over_Delta":float(f"{g:.12g}"),"pulse_half_diamond_upper_bound":float(f"{eps:.12g}"),
            "max_bare_energy_defect_in_Delta":float(f"{2*eps:.12g}"),
            "population_error_30":float(f"{pop_err:.12g}"),"ideal_partner_error_600":rounded(ideal_err),
            "physical_partner_error_600":rounded(joint_err),
            "source_readiness_600":rounded(cap**count),"with_one_raw_business_attempt":rounded(roots*cap**count),
            "mean_uncapped_template_roots":count/roots,"mean_uncapped_heat_births":rounded(count*24/7),
            "mean_uncapped_heat_pulses":rounded(count*48/7)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    result_file = HERE / "results.json"
    if args.check:
        assert result == load("results.json")
    else:
        result_file.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    digest = hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12]
    print("2062",digest)

