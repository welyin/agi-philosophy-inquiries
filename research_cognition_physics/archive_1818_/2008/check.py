"""Check Gauss-allowed transitions, fresh-source currents and the finite-ladder identity."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def load(name):
    return json.loads((HERE/CFG[name]).read_bytes())


def close(a, b):
    if isinstance(a, F) and isinstance(b, F):
        assert a == b, (a, b)
    else:
        assert abs(a-b) < 2e-12, (a, b)


def permitted(d, r, M):
    Z = sum(r**j for j in range(M+1))
    return tuple(sum(r**j for j in range(M+1) if 0 <= j-s*d <= M)/Z for s in (1, -1))


def next_state(role, state, M, active):
    l, h, field, level = state
    charge = int(role != "A")
    material_d = int(role != "B")
    if l == h:
        return state
    b = field-charge*h
    if not active(b):
        return state
    new_field = field+charge*(l-h)
    charge_work = F(new_field**2-field**2, 4)
    work = charge_work+material_d*(l-h)//2
    assert work.denominator == 1
    new_level = level-int(work)
    return (h, l, new_field, new_level) if 0 <= new_level <= M else state


def source_rows(role, b, M):
    q = int(role != "A")
    material_d = int(role != "B")
    for l in (-1, 1):
        for h in (-1, 1):
            left_guard, right_guard = -b-q*(l+h), b
            for j in range(M+1):
                initial = l, h, b+q*h, j
                def verify(state):
                    sl, sh, e, battery = state
                    assert -e == left_guard+q*sl and e == right_guard+q*sh
                    assert 0 <= battery <= M and abs(e) <= M+1
                    # Sum of a common local gap times the two occupations is fixed separately.
                    return (sl+sh, 4*battery+e*e+4*material_d*((1+sh)//2))
                yield initial, verify


def basis_checks(M, selected):
    n = 0
    for role in ("A", "B", "C"):
        for b in range(-M, M+1):
            for state, verify in source_rows(role, b, M):
                for allowed in (lambda x: True, lambda x: x == selected):
                    after = next_state(role, state, M, allowed)
                    assert verify(after) == verify(state)
                    assert next_state(role, after, M, allowed) == state
                    n += 1
    return n


def observed(role, mix, r, M, lo, hi, active=lambda b: True):
    Z = sum(r**j for j in range(M+1))
    up = down = field_gain = ladder_gain = 0
    for b, weight in mix.items():
        for state, verify in source_rows(role, b, M):
            l, h, e, j = state
            after = next_state(role, state, M, active)
            assert verify(after) == verify(state)
            weight0 = weight*r**j/Z*(lo**((l+1)//2)/(1+lo))*(hi**((h+1)//2)/(1+hi))
            _, hh, ee, jj = after
            if hh > h:
                up += weight0
            if hh < h:
                down += weight0
            field_gain += weight0*F(ee*ee-e*e, 4)
            ladder_gain += weight0*(jj-j)
    current = up-down
    close(field_gain+ladder_gain+int(role != "B")*current, 0)
    return {"up": up, "down": down, "net": current, "field_gain_w": field_gain,
            "ladder_gain_w": ladder_gain}


def sample(r, M):
    low_a, low_b = F(CFG["low_A_odds"]), F(CFG["low_B_odds"])
    first = {int(k): F(v) for k, v in CFG["first_source"].items()}
    Z = sum(r**j for j in range(M+1))
    zero = r*0
    def factors(mix):
        return tuple(sum(p*permitted(b, r, M)[i] for b, p in mix.items()) for i in (0, 1))
    mean_1, mean_2 = (sum(permitted(k,r,M))/2 for k in (1, 2))
    t = (1-mean_1)/(1-mean_2)
    second = {-2:t/4, 0:(1-t)/2, 2:t/4+F(1,2)}
    observations = {}
    U0, V0 = factors(first)
    for label, mix in (("I", first), ("II", second)):
        U, V = factors(mix)
        close(U, U0)
        close(V, V0)
        b_ratio = U/V
        lo, hi = low_a*low_b, low_a*r*low_b*b_ratio
        f = sum(v for b, v in mix.items() if b < 0)
        pred_U = r*U+(f-(1-f)*r**(M+1))/Z
        pred_V = (V+(f*r**(M+1)-(1-f))/Z)/r
        actual_C = observed("C", mix, r, M, lo, hi)
        pref = 1/((1+lo)*(1+hi))
        close(actual_C["up"], pref*lo*pred_U)
        close(actual_C["down"], pref*hi*pred_V)
        A = observed("A", mix, r, M, low_a, low_a*r)
        B = observed("B", mix, r, M, low_b, low_b*b_ratio)
        close(A["net"],zero)
        close(B["net"],zero)
        assert actual_C["net"] > 0
        allowed = CFG["selected_flux_class_for_reverse_current"]
        narrowed = observed("C", mix, r, M, lo, hi, lambda b: b == allowed)
        assert narrowed["net"] < 0
        observations[label] = {"background_mass": {str(k):v for k,v in mix.items()},
                                "prob_negative":f, "A":A,"B":B,"C":actual_C,
                                "C_if_only_class_2_passes":narrowed,
                                "C_high_positive":hi/(1+hi),
                                "B_flux_summed_factors":[U,V],
                                "predicted_C_factors":[pred_U,pred_V]}
    # Inspect strict ordering and both sign cases, with the blocked upper endpoint.
    kappas = []
    for d in range(-M,M+1):
        U,V = permitted(d,r,M)
        u,v = permitted(d+1,r,M)
        close(U, r**d * V)
        negative = int(d < 0)
        close(u, r*U+(negative-(1-negative)*r**(M+1))/Z)
        close(v, (V+(negative*r**(M+1)-(1-negative))/Z)/r)
        kappas.append(v/V)
    assert all(x > y for x,y in zip(kappas, kappas[1:]))
    return {"ratio":r,"two_fresh_sources":observations,
            "net_C_difference":observations["I"]["C"]["net"]-observations["II"]["C"]["net"],
            "strictly_decreasing_reverse_acceptance_ratios":kappas}


def printable(x):
    if isinstance(x, dict):
        return {k: printable(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):
        return [printable(v) for v in x]
    if isinstance(x, F):
        return str(x)
    if isinstance(x, float):
        return round(x,14) or 0.0
    return x


def equal_work_moments(r, M):
    sources = []
    for raw in CFG["equal_B_rate_and_first_work_moments_rational_check"]:
        den = sum(raw.values())
        mix = {int(d): F(num,den) for d,num in raw.items()}
        moments = [sum(w*(d**power)*permitted(d,r,M)[i] for d,w in mix.items())
                   for power in (0,1) for i in (0,1)]
        U,V = moments[:2]
        lo, hi = F(1,6), F(1,6)*r*U/V
        obs = observed("C",mix,r,M,lo,hi)
        sources.append({"B_pass_and_flux_moments":moments,"C":obs,
                        "negative_source_fraction":sum(w for d,w in mix.items() if d<0)})
    assert sources[0]["B_pass_and_flux_moments"] == sources[1]["B_pass_and_flux_moments"]
    delta = sources[1]["C"]["net"]-sources[0]["C"]["net"]
    assert delta == F(153081513,5727295420)
    return {"sources":sources,"C_net_second_minus_first":delta}


def run():
    old = load("old_static_gradient")
    M = load("old_ladder")["battery_top"]
    assert M == 4 and CFG["electric_energy_w_per_e_squared"] == "1/4"
    assert load("old_charged_loop")["original_physical_roles"] == ["C","B","A"]
    assert load("old_birth_contact")["fresh_product"]["excited_fraction_at_balance"] == "1/7"
    Fcomp = F(CFG["comparison_exact_ratio"])
    # Recompute the actual geometric ratio without truncating the old stored r printout.
    r = 3**(1-old["static_clock_ratio"])
    close(r,old["new_thermal_ladder_ratio"])
    actual = sample(r,M)
    homogeneous = observed("C", {1:1}, r, M, F(1,6), F(1,6)*r*r)
    previous = old["static_endpoint_example"]["C"]
    close(homogeneous["up"], previous["forward"])
    close(homogeneous["down"], previous["reverse"])
    currents = actual["two_fresh_sources"]
    traffic_gap = sum(currents["I"]["C"][k]-currents["II"]["C"][k] for k in ("up","down"))
    return printable({"checked_gauss_basis_cases":basis_checks(M,2),"K":old["static_clock_ratio"],
                      "standalone_rational_fixture":sample(Fcomp,M),
                      "stronger_exact_first_work_moment_match": equal_work_moments(Fcomp,M),
                      "registered_static_clock":actual,
                      "old_uniform_b1_C_replayed_with_dynamic_field":homogeneous,
                      "registered_C_total_traffic_difference":traffic_gap,
                      "fresh_trials_for_two_sided_95pct_half_gap_hoeffding":
                          math.ceil(math.log(40)/(2*(traffic_gap/2)**2))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    rendered = json.dumps(data, ensure_ascii=False, indent=2)+"\n"
    path = HERE/"results.json"
    if args.check:
        if json.loads(path.read_bytes()) != data:
            raise SystemExit("stored current differs")
    else:
        path.write_text(rendered, encoding="utf8")
    print("2008", hashlib.sha256(rendered.encode()).hexdigest()[:12])
