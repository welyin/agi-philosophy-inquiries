"""Audit of four Yb weak/Stark amplitudes with a common, unknown response."""
import argparse
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
F = Fraction
# Antypas et al., PRA 100, 012503, Table III, positive values of -zeta/beta.
A = (170, 172, 174, 176)
N = tuple(x - 70 for x in A)
Y = tuple(map(F, ("22.81", "23.24", "23.89", "24.12")))
STAT = tuple(map(F, (".22", ".10", ".11", ".10")))
SYSTEM = F(".06")
REF = A.index(174)


def common_interval(shape, scales, allowance):
    intervals = [((y-scales*s-allowance)/q, (y+scales*s+allowance)/q)
                 for y, s, q in zip(Y, STAT, shape)]
    return max(v[0] for v in intervals), min(v[1] for v in intervals)


def minimum_width(shape, allowance):
    """Smallest multiple of the statistical widths for a shared normalization."""
    costs = [F(0)]
    for i, j in product(range(4), repeat=2):
        distance = (Y[i]-allowance)/shape[i] - (Y[j]+allowance)/shape[j]
        scale = STAT[i]/shape[i] + STAT[j]/shape[j]
        costs.append(distance/scale)
    factor = max(costs)
    low, high = common_interval(shape, factor, allowance)
    assert low <= high
    if factor:
        assert low == high
    return float(factor)


def differential_intercept(width):
    # y=a+b(N-104); independent, bounded nuisance displacements.
    points = []
    for i, j in combinations(range(4), 2):
        for si, sj in product((-1, 1), repeat=2):
            vi = Y[i] + si*(width*STAT[i]+SYSTEM)
            vj = Y[j] + sj*(width*STAT[j]+SYSTEM)
            b = (vj-vi)/(N[j]-N[i])
            a = vi-b*(N[i]-104)
            if all(abs(a+b*(n-104)-y)<=width*s+SYSTEM
                   for n,y,s in zip(N,Y,STAT)):
                points.append((a,b))
    assert points and min(b for _,b in points)>0
    vals = [104-a/b for a,b in points]
    return [float(min(vals)),float(max(vals))]


def calculate():
    weak = tuple(F(".989")*n-F(".071")*70 for n in N)
    shapes = {"fixed_weak_charge":weak, "pure_neutron":tuple(map(F,N)),
              "isotope_independent":(F(1),)*4}
    outputs = {}
    for model,q in shapes.items():
        forecast = [Y[REF]*qi/q[REF] for qi in q]
        outputs[model] = {
            "anchored_170_172_174_176_mV_per_cm":list(map(float,forecast)),
            "measured_minus_predicted":list(map(float,[y-p for y,p in zip(Y,forecast)])),
            "minimum_stat_width_if_no_differential_systematic":minimum_width(q,F(0)),
            "minimum_stat_width_with_independent_0p06_bias_mV_per_cm":minimum_width(q,SYSTEM)}
    const = outputs["isotope_independent"]
    assert const["minimum_stat_width_with_independent_0p06_bias_mV_per_cm"] > 3
    for name in ("fixed_weak_charge","pure_neutron"):
        assert outputs[name]["minimum_stat_width_with_independent_0p06_bias_mV_per_cm"] < 2
    qshift = 70*F(".071")/F(".989")
    span = differential_intercept(2)
    assert span[0] < 0 < float(qshift) < span[1]
    swing = (max(Y)-min(Y))/(max(Y)+min(Y))
    y_hi = max(y-2*s-SYSTEM for y,s in zip(Y,STAT))
    y_lo = min(y+2*s+SYSTEM for y,s in zip(Y,STAT))
    return {"models":outputs,"fixed_proton_shift_in_neutrons":float(qshift),
            "compatible_proton_shift_interval_with_two_stat_and_system":span,
            "minimum_relative_transfer_change_each_side_central_flat":float(swing),
            "minimum_relative_transfer_change_each_side_two_stat_and_system_flat":
                float(max(F(0),(y_hi-y_lo)/(y_hi+y_lo))),
            "maximum_anchored_fixed_weak_vs_pure_neutron_separation":max(
                abs(x-y) for x,y in zip(outputs["fixed_weak_charge"]["anchored_170_172_174_176_mV_per_cm"],
                                        outputs["pure_neutron"]["anchored_170_172_174_176_mV_per_cm"]))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    out = calculate()
    target = HERE/"independent_results.json"
    if parser.parse_args().write:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    else:
        assert json.loads(target.read_bytes()) == out
        print("2926 independent comparison passed")
