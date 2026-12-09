"""Independent 2D dimer density and recoil check; hbar=1."""
import argparse
import itertools
import json
import math
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")


def form(x):
    return math.asinh(x) / (x * math.hypot(1., x)) if x else 1.


def quadrature(x, panels=512):
    widths = 0.
    for j in range(panels + 1):
        t = j / panels
        weight = 1 if j in (0, panels) else (4 if j % 2 else 2)
        widths += weight / (1 + 4 * x*x * t * (1-t))
    return widths / (3 * panels)


def responses(q, mass, binding):
    x = q / (4 * math.sqrt(mass * binding))
    f = form(x)
    elastic = 4 * f*f
    total = 2 + 2*form(2*x)
    recoil = q*q / (4*mass)
    first = q*q / mass
    return {
        "binding": binding, "form_normalized": f,
        "dimer_recoil_energy": recoil,
        "trimer_recoil_energy": q*q / (6*mass),
        "dimer_dissociation_continuum_onset": recoil + binding,
        "static_total": total, "elastic_weight": elastic,
        "elastic_fraction_of_static_weight": elastic / total,
        "energy_weighted_total": first,
        "energy_weighted_elastic_fraction": elastic * recoil / first,
        "inelastic_moment_above_threshold":
            first - elastic*recoil - (total-elastic)*(recoil+binding),
    }


def calculate():
    result = {}
    for q in (1., 2., 4.):
        record = responses(q, 1., 1.)
        assert record["inelastic_moment_above_threshold"] >= 0
        assert abs(quadrature(q/4)-form(q/4)) < 1.e-9
        assert abs(record["trimer_recoil_energy"]/record["dimer_recoil_energy"]-2/3) < 1.e-15
        points = [responses(p,m,b) for p,m,b in itertools.product(
            (.995*q,1.005*q),(.995,1.005),(.99,1.01))]
        keys = ("form_normalized","energy_weighted_elastic_fraction",
                "dimer_recoil_energy","dimer_dissociation_continuum_onset")
        record["conditional_calibration_box"] = {
            k:[min(pt[k] for pt in points),max(pt[k] for pt in points)] for k in keys}
        scaled = responses(q/1.04, 1./1.04, 1./1.04)
        for k in ("form_normalized", "static_total", "energy_weighted_elastic_fraction"):
            assert math.isclose(record[k],scaled[k], rel_tol=1.e-13)
        for k in ("dimer_recoil_energy","trimer_recoil_energy","dimer_dissociation_continuum_onset"):
            assert math.isclose(record[k],1.04*scaled[k],rel_tol=1.e-13)
        result[str(int(q))] = record
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args = p.parse_args()
    data = calculate()
    if args.write:
        OUT.write_text(json.dumps(data,indent=2) + "\n",encoding="utf-8")
    elif data != json.loads(OUT.read_text(encoding="utf-8")):
        raise SystemExit("3018 independent data mismatch")
    print("3018 finite momentum, elastic and dissociative recoil checks passed")
