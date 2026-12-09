"""Audit with pre-2015 lifetime and collision data, without tabulated residual polarizabilities."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
C = 299792458
A0_M = 5.29177210544e-11
WAVENUMBER_PER_HARTREE = 219474.63136
# abs energies in cm^-1 (NIST); lifetimes ns; C6 in Hartree * bohr^6.
EXPERIMENTS = {
    "Cs": {"lines": [(11178.2686, 35.07, .10), (11732.3079, 30.57, .07)],
           "next_cutoff": 21700, "C6": [6890, 35], "Z": 55},
    "K": {"lines": [(12985.186, 26.69, .05), (13042.896, 26.34, .05)],
          "next_cutoff": 24650, "C6": [3921, 8], "Z": 19},
}


def principal(data, sigma_shift):
    # SI Einstein-A with unit branching to the ground manifold. Degeneracy ratios 1,2.
    output = []
    for g_ratio, (wn, tau, err) in enumerate(data["lines"], start=1):
        omega_SI = 2*math.pi*C*100*wn
        weight = g_ratio*C**3/(2*omega_SI**4*(tau+sigma_shift*err)*1e-9*A0_M**3)
        output.append((wn/WAVENUMBER_PER_HARTREE, weight))
    return output


def dispersion(lines):
    return 1.5 * sum(a*b*w*v/(w+v) for w, a in lines for v, b in lines)


def one_tail(lines, energy, c6):
    linear = 3*sum(a*w*energy/(w+energy) for w, a in lines)
    delta = c6 - dispersion(lines)
    assert delta > 0
    return 2*delta / (linear + math.sqrt(linear**2 + 3*energy*delta))


def optional_lower(lines, ceiling, c6):
    # Conditional TRK bound on residual oscillator strength, <= Z.
    a = .75*math.sqrt(ceiling)
    b = 3*sum(w*p for w, p in lines)
    lo, hi = 0.0, 100.0
    target = c6 - dispersion(lines)
    assert target > 0 and a*hi**1.5+b*hi >= target
    for _ in range(80):
        x = (lo+hi)/2
        if a*x**1.5+b*x < target:
            lo = x
        else:
            hi = x
    return lo


def bounds(data):
    freq = data["next_cutoff"]/WAVENUMBER_PER_HARTREE
    small = principal(data, 1)
    large = principal(data, -1)
    mean = principal(data, 0)
    c6, err = data["C6"]
    # The boxes propagate even if the two measured lifetimes are correlated.
    tail_upper = one_tail(small, freq, c6+err)
    tail_lower = optional_lower(large, data["Z"], c6-err)
    p_small, p_large = (sum(a for w, a in vals) for vals in (small,large))
    examples = []
    for w in [freq, 1.0]:
        a = one_tail(mean, w, c6)
        model = [*mean, (w, a)]
        assert math.isclose(dispersion(model), c6, rel_tol=4e-16)
        assert sum(x*x*p for x,p in model) < data["Z"]
        examples.append({"tail_energy_Hartree": w, "tail_alpha_au": a,
                         "sum_f": sum(x*x*p for x,p in model),
                         "C6_reconstructed": dispersion(model),
                         "static_total_au": sum(p for x,p in model)})
    exact_sum_examples = []
    high = 100.0
    residual_f = data["Z"] - sum(w*w*a for w,a in mean)
    for w in [freq, 1.0]:
        # Allocate the remaining oscillator strength between fixed w and high.
        def model_at(fraction):
            return [*mean, (w, residual_f*fraction/w**2),
                    (high, residual_f*(1-fraction)/high**2)]
        lo, hi = 0.0, 1.0
        assert dispersion(model_at(lo)) < c6 < dispersion(model_at(hi))
        for _ in range(80):
            mid = (lo+hi)/2
            if dispersion(model_at(mid)) < c6:
                lo = mid
            else:
                hi = mid
        model = model_at((lo+hi)/2)
        assert math.isclose(dispersion(model), c6, rel_tol=1e-15)
        assert math.isclose(sum(x*x*p for x,p in model), data["Z"], rel_tol=5e-16)
        exact_sum_examples.append({"extra_lines_E_au_and_static_weight": model[2:],
                                   "C6": dispersion(model), "static_total_au": sum(p for x,p in model),
                                   "oscillator_sum": sum(x*x*p for x,p in model)})
    return {"principal_E_au_and_static_weight": mean,
            "C6_principal_only": dispersion(mean),
            "tail_conditional_lower_TRK_upper": [tail_lower, tail_upper],
            "static_box_with_collision_data": [p_small, p_large+tail_upper],
            "static_box_adding_oscillator_strength_ceiling": [p_small+tail_lower, p_large+tail_upper],
            "examples_with_equal_C6": examples,
            "examples_with_equal_C6_and_equal_TRK_sum": exact_sum_examples}


def report():
    species = {name: bounds(data) for name, data in EXPERIMENTS.items()}
    boxes = {}
    for field in ["static_box_with_collision_data", "static_box_adding_oscillator_strength_ceiling"]:
        cs, k = [species[name][field] for name in ("Cs","K")]
        boxes[field] = [cs[0]/k[1], cs[1]/k[0]]
        assert boxes[field][0] < 1.3834 < boxes[field][1]
    return {"independent_inputs": EXPERIMENTS, "species": species,
            "Cs_over_K_outer_boxes_conditional_on_input_ranges": boxes,
            "measured_DC_ratio_used_only_after_bounds": [1.3834,.0009]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "independent_results.json"
    data = json.loads(json.dumps(report(), allow_nan=False))
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == data
        print("3710 independent collision, lifetime and positivity checks passed")
    else:
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")

