"""一个已付外出壳与可分批返回的同一路零壳。--check 与冻结结果逐字比较。"""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path


def fact(x):
    return {"exact": str(x), "value": round(float(x), 12)}


def crossings(outgoing, initial_middle, returns, radii):
    middle = initial_middle
    energy = outgoing
    details = []
    for incoming, radius in zip(returns, radii, strict=True):
        before_inner = middle - energy
        exterior = middle + incoming
        assert radius > 2*exterior and incoming > 0 and energy > 0
        after = energy * (radius-2*exterior)/(radius-2*middle)
        future_middle = exterior-after
        assert (radius-2*before_inner)*(radius-2*exterior) == (radius-2*middle)*(radius-2*future_middle)
        gained = incoming + (energy-after)
        assert future_middle-before_inner == gained
        details.append({"crossing_radius": str(radius), "outgoing_after": str(after),
                        "incoming_after": str(gained), "future_middle_mass": str(future_middle)})
        energy, middle = after, exterior
    return energy, details


def radial_delay(m, first, second):
    return 2 * (second-first + 2*m*math.log1p((second-first)/(first-2*m)))


def falling_clock(m, start, proper):
    initial = math.sqrt(start/(2*m))
    final = (initial**3 - 3*proper/(4*m))**(1/3)
    assert final > 1
    def primitive(x):
        return x**3/3 - x**2/2 + x - math.log1p(x)
    advance = 4*m*(primitive(initial)-primitive(final))
    # Independent numerical integration in the proper time of the freely falling probe.
    n = 1000
    step = proper/n
    def integrand(t):
        radius = (start**1.5 - 1.5*math.sqrt(2*m)*t)**(2/3)
        return 1/(1+math.sqrt(2*m/radius))
    simpson = step/3 * (integrand(0)+integrand(proper)
                        + sum((4 if i%2 else 2)*integrand(i*step) for i in range(1,n)))
    assert abs(advance-simpson) < 1e-11
    return 2*m*final**2, advance


def continuous_profile(m, outgoing, total, first, last):
    slope = (last-first)/total
    a = first-2*m
    b = slope-2
    predicted = outgoing * (math.exp(-2*total/a) if b == 0 else math.exp(-2/b*math.log1p(b*total/a)))
    intervals = {}
    for n in (2,8,64,512):
        h = total/n
        def approx(offset):
            terms = []
            for j in range(n):
                r = first+(j+offset)*slope*h
                terms.append(math.log1p(-2*h/(r-2*(m+j*h))))
            return outgoing*math.exp(math.fsum(terms))
        left, right = approx(0), approx(1)
        assert left <= predicted <= right
        intervals[str(n)] = [round(left, 12), round(right, 12)]
    return {"continuous_outgoing": round(predicted,12), "left_right_brackets": intervals}


def calculate():
    inner, middle, outgoing = F(3,2), F(2), F(1,2)
    returns = [F(3,8)]*2
    total = sum(returns)
    assert middle-inner == outgoing
    cases = {}
    for label, radii in (("spread", [F(12),F(20)]), ("narrow", [F(14),F(18)])):
        final, labels = crossings(outgoing,middle,returns,radii)
        effective = 2*middle + 2*total/(1 - final/outgoing)
        low = outgoing * 2*total/(max(radii)-2*middle)
        high = outgoing * 2*total/(min(radii)-2*middle)
        assert low < outgoing-final < high and min(radii)<effective<max(radii)
        cases[label] = {"crossings":labels, "transfer_from_original_outgoing":fact(outgoing-final),
                        "effective_single_radius":fact(effective), "sharp_total_loss_range":[str(low),str(high)],
                        "energy_weighted_mean_radius":str(sum(i*r for i,r in zip(returns,radii))/total)}
    delta_energy = F(cases["spread"]["transfer_from_original_outgoing"]["exact"])-F(cases["narrow"]["transfer_from_original_outgoing"]["exact"])
    m = float(middle+returns[0])
    probe_r_end, v = falling_clock(m,80.,24.)
    left, right = 12., probe_r_end
    for _ in range(70):
        mid = (left+right)/2
        if radial_delay(m,12.,mid) < v:
            left = mid
        else:
            right = mid
    pred_r2 = (left+right)/2
    assert abs(radial_delay(m,12.,pred_r2)-v)<1e-12
    e1=outgoing*(1-2*returns[0]/(12-2*middle))
    e2=float(e1)*(1-2*float(returns[1])/(pred_r2-2*m))
    return {"geometry_units":"G=c=1, toy positive transparent shells in untrapped vacuum",
            "cases":cases, "gain_difference_same_centroid":fact(delta_energy),
            "clock_holdout":{"intermediate_mass":m,"first_crossing_radius":12,"probe_first_radius":80,
                             "probe_specific_energy":1,"probe_proper_interval":24,
                             "predicted_probe_second_radius":round(probe_r_end,12),
                             "advanced_time_between_returns":round(v,12),"predicted_second_crossing_radius":round(pred_r2,12),
                             "predicted_final_outgoing_energy":round(e2,12)},
            "continuum_of_positive_returns":continuous_profile(float(middle),float(outgoing),float(total),12.,20.)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = (json.dumps(calculate(),ensure_ascii=False,indent=2)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("2402 independent comparison failed")
    else:
        with path.open("xb") as f:
            f.write(data)
    print("2402 independent",hashlib.sha256(data).hexdigest()[:12])
