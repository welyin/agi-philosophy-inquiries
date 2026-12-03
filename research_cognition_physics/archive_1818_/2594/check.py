"""One mechanical carriage and real finite Gibbs tickets on the charged two-row ladder."""
import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent


def hist_by_placement(n, left, right):
    right_row = 1-(right-left)%2
    holes = {2*(left-1), 2*(right-1)+right_row}
    histogram = Counter()

    def fill(free, horizontal):
        if not free:
            histogram[horizontal] += 1
            return
        a = min(free)
        for b in (a ^ 1, a+2):
            if b in free:
                fill(free-{a, b}, horizontal+int(b==a+2))
    fill(set(range(2*n))-holes, 0)
    return histogram


def hist_by_formula(n, left, right):
    a, b = left-1, n-right
    out = Counter()
    for h in range(a//2+1):
        for t in range(b//2+1):
            out[right-left+2*(h+t)] += math.comb(a-h,h)*math.comb(b-t,t)
    return out


def ticket_accept(income, beta, cap):
    # Income belongs to the ladder and carriage; the Gibbs ticket loses that many units.
    weights = [math.exp(-beta*h) for h in range(cap+1)]
    return sum(w for h,w in enumerate(weights) if 0<=h-income<=cap)/sum(weights)


def material_case(data, right):
    n, i = data["columns"], data["left_hole_top_column"]
    hist = hist_by_placement(n,i,right)
    assert hist == hist_by_formula(n,i,right)
    beta = data["beta_times_ticket_gap"]
    low, high = data["detent_min"], data["detent_max"]
    cap = data["ticket_top_level"]
    initial = data["predeclared_forward_step_from"]
    rows = []
    for h, count in hist.items():
        for k in range(low,high+1):
            e = k*k+k*h
            w = count*math.exp(-beta*e)
            rows.append((h,k,e,w))
    part = sum(w for h,k,e,w in rows)
    def mean(function):
        return sum(w*function(h,k,e) for h,k,e,w in rows)/part
    ex, ee = mean(lambda h,k,e:k), mean(lambda h,k,e:beta*e)
    signed = {}
    for h,k,e,w in rows:
        if k==initial:
            m = 2*k+1+h
            assert m%2 == (1+right-i)%2 and abs(m)<=cap
            signed[str(m)] = w/part*ticket_accept(m,beta,cap)
    return {
        "horizontal_count_degeneracy": dict(sorted(hist.items())),
        "clamped_zero_partition_without_common_energy": sum(hist.values()),
        "free_partition_without_common_energy": part,
        "mean_readout_in_notches": ex,
        "mean_horizontal_squared_flux": mean(lambda h,k,e:h),
        "elastic_energy_over_kBT": mean(lambda h,k,e:beta*k*k),
        "field_energy_shift_over_kBT": mean(lambda h,k,e:beta*k*h),
        "mean_energy_minus_common_over_kBT": ee,
        "heat_capacity_over_kB": mean(lambda h,k,e:(beta*e-ee)**2),
        "T_times_slope_of_readout_with_temperature_in_notches":
            mean(lambda h,k,e:(k-ex)*(beta*e-ee)),
        "probability_of_initial_notch_in_all_equilibrium_trials":
            mean(lambda h,k,e:float(k==initial)),
        "all_trials_joint_initial_notch_success_and_ticket_paid": signed,
        "all_trials_initial_notch_and_success": sum(signed.values())}


def gauss_test():
    tested = 0
    for n in (3,4,5):
        for left in range(1,n+1):
            for right in range(left,n+1):
                row = 1-(right-left)%2
                holes = {(left,0),(right,row)}
                for top in itertools.product(range(-2,3), repeat=n-1):
                    prefix = 0
                    hx = 0
                    for col,x in enumerate(top,1):
                        prefix += sum((-1)**(col-1+r) for r in (0,1)
                                      if (col,r) not in holes)
                        hx += x*x+(prefix-x)**2
                    assert hx%2 == (right-left)%2 and hx>=right-left
                    tested += 1
    return tested


def rounded(value):
    if isinstance(value, dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, float):
        return float(f"{value:.12g}")
    return value


def compute():
    d = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    assert (d["longitudinal_single_field_change_per_notch_in_ticket_units"],
            d["bare_elastic_energy_per_notch_squared_in_ticket_units"]) == (1,1)
    assert d["segment_length_at_zero_in_notch_units"] == d["zero_field_cost_in_ticket_units"] == 200
    near, far = (material_case(d,j) for j in d["right_hole_columns"])
    zkey = "free_partition_without_common_energy"
    ukey = "mean_energy_minus_common_over_kBT"
    odds = far[zkey]/near[zkey]
    f, u = -math.log(odds), far[ukey]-near[ukey]
    assert odds>1 and math.isclose(near["clamped_zero_partition_without_common_energy"],55.)
    for m in range(25):
        forward = ticket_accept(m,.5,24)
        backward = ticket_accept(-m,.5,24)
        assert math.isclose(forward/backward, math.exp(-.5*m), rel_tol=1e-12)
    theta = 1+2*math.exp(-6.5)/(1-math.exp(-19.5))
    return rounded({"round":2594, "near":near, "far":far,
                    "clamped_far_to_near":1/55, "released_far_to_near":odds,
                    "free_energy_far_minus_near_in_kBT":f,
                    "mean_energy_far_minus_near_in_kBT":u,
                    "reversible_heat_into_package_in_kBT":u-f,
                    "equilibrium_excited_to_matching_partition_bound_per_endpoint":
                        15*math.exp(-70)*theta**34,
                    "max_log_odds_change_for_two_dimensionless_errors_point001_and_extra_energy_point02":
                        2*(.001*49+.001*70+.02),
                    "off_shell_integer_configurations_checked":gauss_test()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = json.dumps(compute(), ensure_ascii=False, indent=2)+"\n"
    target = HERE/"results.json"
    if check:
        assert target.read_text(encoding="utf-8") == result
    else:
        target.write_text(result, encoding="utf-8")
    print("2594 primary OK",hashlib.sha256(result.encode()).hexdigest()[:12])
