"""Same-cavity work signs, causal memory storage and a number-spectrum holdout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fermi(gap_K, temp):
    return 1 / (1 + math.exp(gap_K / temp))


def cavity_vacuum(n, eta, thermal_photons):
    noise = (1 - eta) * thermal_photons
    return (1 - eta / (1 + noise))**n / (1 + noise)


def delay_terms(ex, time_ns, qubit_gap, cavity_gap, qubit_temp, cavity_temp):
    eta = math.exp(-time_ns / ex["cavity_relaxation_ns"])
    keep = math.exp(-time_ns / ex["qubit_relaxation_ns"])
    pop = fermi(qubit_gap, qubit_temp)
    bath = 1 / math.expm1(cavity_gap / cavity_temp)
    return eta, bath, pop + (1 - pop) * keep, pop * (1 - keep)


def work(p, terms, photons):
    eta, bath, excited_from_e, excited_from_g = terms
    vacuum_e = cavity_vacuum(0, eta, bath)
    vacuum_g = sum(cavity_vacuum(n, eta, bath) for n in photons) / len(photons)
    return p * (2 * excited_from_e - 1) * vacuum_e + (1 - p) * (2 * excited_from_g - 1) * vacuum_g


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return float(format(x, ".10g")) if isinstance(x, float) else x


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    ex, si, challenge = cfg["experiment"], cfg["si"], cfg["delay_challenge"]
    gap = ex["frequency_qubit_GHz"] * 1e9 * si["h_J_s"]
    g = gap / si["k_J_K"]
    gd = ex["frequency_cavity_GHz"] * 1e9 * si["h_J_s"] / si["k_J_K"]
    low, mid = [fermi(g, t) for t in ex["effective_preparation_temperature_K"]]
    very_hot_min = fermi(g, ex["hot_temperature_lower_K"])
    residual, dr = ex["sequential_residual_excitation_and_width"]
    p_bath = fermi(g, ex["qubit_bath_K_and_width"][0])
    # In the ideal pulse preparation a fraction b of runs intentionally flips the system.
    def prep(pop):
        return {"p_e": pop, "random_pi_probability": (pop - p_bath) / (1 - 2 * p_bath),
                "system_energy_from_preparation_over_gap": pop - p_bath,
                "work_off_ideal": 2 * pop - 1,
                "population_drop_central": pop - residual,
                "population_drop_width_interval": [pop - residual - dr, pop - residual + dr],
                "ideal_record_sign_requires_false_over_true_less_than": pop / (1 - pop)}
    def fraction(p_high):
        return (mid - low) / (p_high - low)
    weight = [fraction(0.5), fraction(very_hot_min)]
    assert 0 < weight[0] < weight[1] < 1
    tau = -ex["cavity_relaxation_ns"] * math.log(challenge["single_photon_survival"])
    qs, dqs = ex["qubit_bath_K_and_width"]
    ds, dds = ex["cavity_bath_K_and_width"]
    pairs = challenge["ground_conditioned_Fock_equal_mixtures"]
    nmean = challenge["ground_conditioned_cavity_finite_mean"]
    assert all(sum(pair) == nmean * len(pair) for pair in pairs)
    delayed = []
    for pair in pairs:
        w0 = work(low, delay_terms(ex, 0, g, gd, qs, ds), pair)
        assert abs(w0 - low) < 1e-14
        wt = work(low, delay_terms(ex, tau, g, gd, qs, ds), pair)
        delayed.append({"Fock_pair": pair, "immediate": w0, "delayed": wt})
    assert delayed[0]["delayed"] > 0 > delayed[1]["delayed"]
    # Independent enclosure over temperature box. e-branch product is positive,
    # g-branch negative. Both excited probabilities grow with qubit bath T.
    # Bound vacuum as product v0*b**n, v0 decreases and b increases with bath T.
    terms_lo = delay_terms(ex, tau, g, gd, qs-dqs, ds-dds)
    terms_hi = delay_terms(ex, tau, g, gd, qs+dqs, ds+dds)
    eta, nlo, elo, glo = terms_lo
    _, nhi, ehi, ghi = terms_hi
    vlo, vhi = cavity_vacuum(0,eta,nhi), cavity_vacuum(0,eta,nlo)
    low_base, high_base = 1-eta*vhi, 1-eta*vlo
    for data in delayed:
        pair = data["Fock_pair"]
        wmin = low*(2*elo-1)*vlo - (1-low)*(1-2*glo)*vhi*sum(high_base**n for n in pair)/len(pair)
        wmax = low*(2*ehi-1)*vhi - (1-low)*(1-2*ghi)*vlo*sum(low_base**n for n in pair)/len(pair)
        assert wmin <= data["delayed"] <= wmax
        data["temperature_box"] = [wmin, wmax]
    assert delayed[0]["temperature_box"][0] > 0 > delayed[1]["temperature_box"][1]
    left, right = 0., 10 * ex["cavity_relaxation_ns"]
    for _ in range(64):
        t = (left + right) / 2
        if work(low, delay_terms(ex,t,g,gd,qs,ds), [nmean]) > 0:
            left = t
        else:
            right = t
    assert abs(work(low,delay_terms(ex,(left+right)/2,g,gd,qs,ds),[nmean])) < 2e-14
    return clean({"Delta_J":gap, "Delta_over_k_K":g,
                  "nominal_preparations": {k:prep(p) for k,p in (("0.17K",low),("0.40K",mid))},
                  "affine_weight_hot_interval":weight,
                  "nominal_base_population":p_bath,
                  "no_write_integrated_hot_w_range":[2*very_hot_min-1, 0],
                  "no_write_equal_populations_full_pi_w":0,
                  "no_write_coherent_quarter_turn_abs_w_nominal": (1-2*p_bath)/2,
                  "ambiguous_transfer_or_loss_budget_at_0p17_for_positive_power":low-residual-dr,
                  "continuous_pulse_duration_ns_rounded":math.pi*ex["inverse_Omega_ns_rounded"],
                  "simple_spontaneous_energy_ceiling_in_gap_units":math.pi*ex["inverse_Omega_ns_rounded"]/ex["qubit_relaxation_ns"],
                  "delay_ns":tau, "delayed_work_in_qubit_gap":delayed,
                  "latest_positive_over_all_number_distributions_with_mean9_central_baths_ns":(left+right)/2})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = calculate()
    txt = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    dest = HERE / "results.json"
    if check:
        assert json.loads(dest.read_bytes()) == result
    else:
        dest.write_text(txt, encoding="utf8")
    print("2032", hashlib.sha256(txt.encode()).hexdigest()[:12])
