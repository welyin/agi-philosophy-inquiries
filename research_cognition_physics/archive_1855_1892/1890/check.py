"""Three-level neutral return after strain on the actual six-state heat carrier."""
import argparse
import cmath
import hashlib
import json
import math
import random
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def echo(eigenphases, periods):
    return abs(sum(cmath.exp(-1j*periods*x) for x in eigenphases)/3)**2


def third(p1, p2):
    a, b = 9*p1, 9*p2
    return (-a**3/2 + 4.5*a*a - 12*a + 9 + 1.5*(a-1)*b)/9


def interval(p1_range, p2_range):
    candidates = []
    alo, ahi = [9*p for p in p1_range]
    for p2 in p2_range:
        points = [alo, ahi]
        root = math.sqrt(1+9*p2)
        points.extend(a for a in [3-root, 3+root] if alo < a < ahi)
        candidates.extend(third(a/9, p2) for a in points)
    return [max(0, min(candidates)), min(1, max(candidates))]


def finite_port(lam, copies, angle, periods):
    theta = angle / copies
    v = math.cos(theta)**2
    cs = math.cos(theta)*math.sin(theta)
    cycles = copies*periods
    diagonal_old_weight = math.exp(2*cycles*math.log1p(-math.sin(theta)**2))
    coherence = sum((v*complex(v, -cs*(x-y)))**cycles
                    for i, x in enumerate(lam) for y in lam[i+1:])
    prob = (1+2*diagonal_old_weight+2*coherence.real)/9
    return prob, [(1-diagonal_old_weight)*(1/(1+v)-e) for e in (0, 1)]


def explicit_heat_port(lam, copies, angle, periods, energy):
    """Cycle actual six-state flags using the measured partial-SWAP reduced map."""
    v = math.cos(angle/copies)**2
    cs = math.sin(angle/copies)*math.cos(angle/copies)
    banks = [lam+[0.]*3, [0.]*3+lam]
    singlet = 0j
    for i in range(3):
        for j in range(3):
            state = [[0j]*6 for _ in range(6)]
            state[3*energy+i][3*energy+j] = 1.
            for _ in range(copies*periods):
                for bank in banks:
                    trace = sum(state[k][k] for k in range(6))
                    state = [[(v-1j*cs*(bank[k]-bank[l]))*state[k][l] +
                              ((1-v)*bank[k]*trace if k == l else 0.)
                              for l in range(6)] for k in range(6)]
            singlet += state[i][j]+state[i+3][j+3]
    assert abs(singlet.imag) < 1e-11
    return singlet.real/9


def sharp_min_loss(span):
    return (4/9)*(math.sin(span/2)**2+2*math.sin(span/4)**2)


def unwrapped_diameter(loss):
    if loss >= sharp_min_loss(math.pi):
        return math.pi
    lo, hi = 0., math.pi
    for _ in range(70):
        mid = (lo+hi)/2
        if sharp_min_loss(mid) > loss:
            hi = mid
        else:
            lo = mid
    return hi


def run():
    config = read("inputs.json")
    lam = read(config["colour_source"])["source_probabilities"]
    heat = read(config["heat_source"])
    qmax = read(config["carrier"])["maximum_heat"]
    delta = heat["equation_of_state"]["gap"]
    pc, ph = [float(Fraction(heat["preparation"][key])) for key in ["cold_population","hot_population"]]
    assert abs((ph-pc)*delta-qmax) < 2e-9
    exchange = config["contact_sin_squared_in_delivery"]
    dplus, dminus = (1-pc)*ph*exchange, pc*(1-ph)*exchange
    eps = config["strain"]
    gain = config["relative_exchange_slope_in_KG_energy"]
    base_time = 2*math.pi/(eps*gain)
    angle = base_time*eps*gain
    copies = config["samples_per_energy_bank_per_time_unit"]
    phase = [angle*(x-1/3) for x in lam]
    for e in (0, 1):
        assert abs(explicit_heat_port(lam, 5, 0.81, 2, e)
                   - finite_port(lam, 5, 0.81, 2)[0]) < 1e-12
    p_ideal, p_finite, budgets, rows = [], [], [], []
    for n in (1, 2, 3):
        p = echo(phase, n)
        finite, spill = finite_port(lam, copies, angle, n)
        err = n*2*angle**2/copies
        assert abs(p-finite) < err
        rows.append({"periods": n, "ideal_singlet": p, "finite_singlet": finite,
                     "conditional_probability_error_budget": err,
                     "ready_trial_joint_success": (dplus+dminus)*finite,
                     "incremental_target_energy_from_programs_if_B_low_or_high": [delta*q for q in spill],
                     "active_programs": 2*copies*n})
        p_ideal.append(p)
        p_finite.append(finite)
        budgets.append(err)
    width = config["cutoff_halfwidth_each_population_test"]
    boxes = [[max(0, p-width-e), min(1, p+width+e)] for p,e in zip(p_finite, budgets)]
    bound = interval(boxes[0], boxes[1])
    full_bound = [max(0, bound[0]-budgets[2]-width), min(1, bound[1]+budgets[2]+width)]
    assert full_bound[0] < p_finite[2] < full_bound[1] < 0.5
    rng = random.Random(1890)
    for _ in range(350):
        test = [rng.uniform(-12, 12) for _ in range(3)]
        assert abs(echo(test, 3)-third(echo(test, 1), echo(test, 2))) < 1e-12
        d = rng.uniform(0, math.pi)
        middle = rng.uniform(0, d)
        observed_loss = 1-echo([0, middle, d], 1)
        assert sharp_min_loss(d)-1e-12 <= observed_loss <= 8*math.sin(d/2)**2/9+1e-12
    assert abs(echo(phase, 3)-third(p_ideal[0], p_ideal[1])) < 1e-12
    alias = [0., 2*math.pi, 4*math.pi]
    dmax = unwrapped_diameter(1-config["benchmark_neutral_return_lower"])
    max_samples_per_bank = 3*copies
    stock = math.ceil(2.25*max_samples_per_bank)
    margin = min(ph,1-ph)-max_samples_per_bank/stock
    assert margin > 0
    return {"delivery_prob_forward_reverse_any": [dplus,dminus,dplus+dminus],
            "one_time_unit_natural_KG": base_time, "strain_times_physical_energies_after_scalar_subtraction":
                [eps*gain*(x-1/3) for x in lam], "timing_table": rows,
            "material_independent_P3_from_ideal_P1_and_P2": third(p_ideal[0],p_ideal[1]),
            "new_observed_P3_outer_window_from_first_two": full_bound,
            "static_or_uncoupled_colour_return": 1,
            "sharp_phase_span_if_return_at_least_99_percent": dmax,
            "finite_strain_energy_slope_diameter_upper_KG_in_example": dmax/(base_time*abs(eps)),
            "untested_integer_mask_returns_at_T_2T_3T_and_half_T": [echo(alias,n) for n in (1,2,3,.5)],
            "max_prelaunch_source_count_for_3T": stock,
            "log10_shortfall_probability_upper_Hoeffding": math.log10(2)-2*stock*margin**2/math.log(10)}


def normalized(x):
    if isinstance(x, dict):
        return {k: normalized(v) for k, v in x.items()}
    if isinstance(x, list):
        return [normalized(v) for v in x]
    if isinstance(x, float):
        return float(f"{x:.9g}") if abs(x)>1e-10 else 0.
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = normalized(run())
    target = ROOT / "results.json"
    if args.check:
        assert report == read("results.json"), "Results changed"
    else:
        target.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print("1890", hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:12])
