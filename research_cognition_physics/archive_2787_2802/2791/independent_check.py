"""Enumerate both ticket signs, both thermal masks and both real battery debits."""
import argparse
import itertools
import json
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
getcontext().prec = 65
D = Decimal


def decimal_ratio(s):
    f = Fraction(s)
    return D(f.numerator) / D(f.denominator)


def measure(r, c, shared):
    same = first = second = joint = D(0)
    for x,y,i,j in itertools.product(range(2),repeat=4):
        field = D("0.25") + (-1 if x == y else 1)*c*c
        a = r if i else 1-r
        b = r if j else 1-r
        mask = (a if i == j else 0) if shared else a*b
        w = field * mask
        z,t = x^i,y^j
        debit_a, debit_b = D("3.2")*(z-i), D("3.2")*(t-j)
        same += w*int(z==t)
        first += w*debit_a
        second += w*debit_b
        joint += w*debit_a*debit_b
    assert abs(first-D("3.2")*(D("0.5")-r)) < D("1e-58")
    cov = joint-first*second
    target = D("0.5")-2*c*c*(1 if shared else (1-2*r)**2)
    assert abs(same-target) < D("1e-58")
    if not shared:
        assert abs(cov + D("3.2")**2 * (1-2*r)**2 * c*c) < D("1e-56")
    return same,cov


def run():
    archive = HERE.parent
    geometry = json.loads((archive.parent / "archive_1219_1233/1230/results.json").read_text(encoding="utf8"))
    menus = geometry["groups"]["continuum_kernel_and_independent_geometry"]["menus"]
    c_small = decimal_ratio(menus[0]["exact_c_upper"])
    c_large = decimal_ratio(menus[1]["exact_c_lower"])
    assert c_small < c_large
    ratio = (D(-8)/5*D(2).ln()).exp()
    r_match = ratio/(1+ratio)
    z = D("1.5") + D("0.5")*ratio
    first_moved = (D("1.5")*D("0.45") - D("0.5")) / z
    r_hot = r_match*(1-first_moved)
    values=[]
    for r in (r_match,r_hot):
        s = measure(r,c_small,False)
        l = measure(r,c_large,False)
        shared_small=measure(r,c_small,True)
        shared_large=measure(r,c_large,True)
        values.append({"r":str(r), "min_ideal_same_ticket_area_difference":str(s[0]-l[0]),
                       "min_ideal_cross_battery_covariance_difference":str(s[1]-l[1]),
                       "shared_mask_same_ticket_difference":str(shared_small[0]-shared_large[0])})
    change=D(values[1]["min_ideal_same_ticket_area_difference"])-D(values[0]["min_ideal_same_ticket_area_difference"])
    assert change > 0
    assert abs(D(values[0]["shared_mask_same_ticket_difference"])-D(values[1]["shared_mask_same_ticket_difference"])) < D("1e-58")
    return {"round":2791,"boundary_values":values,"ideal_thermal_by_area_cross_difference_lower":str(change)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    values=run()
    path=HERE/"independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    else:
        assert json.loads(path.read_text(encoding="utf8"))==values
    print("2791: ticket coincidence, paired battery flow and shared-mask comparison")
