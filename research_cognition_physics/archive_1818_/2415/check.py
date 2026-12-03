"""Conditional finite chiral CFT window. Units v=hbar=k_B=1; b=pi*T."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 10) or 0.0
    return obj


def channel(c, b, length):
    x = b*length
    f = b/math.tanh(x) if x else 1/length
    g = (b/math.sinh(x))**2 if x else 1/length**2
    delta_s = c/6*math.log(math.sinh(x)/x) if x else 0
    return {
        "entropy": c/6*math.log(length) + delta_s,
        "d1": c/6*f,
        "d2": -c/6*g,
        "tpp": c*b*b/(12*math.pi),
        "entropy_current": c*b/6,
        "vacuum_delta_K": c*x*x/36,
        "vacuum_delta_S": delta_s,
        "f": f,
    }


def aggregate(charges, bs, length):
    parts = [channel(c, b, length) for c, b in zip(charges, bs)]
    csum = sum(charges)
    def add(key):
        return sum(part[key] for part in parts)
    slack = 2*math.pi*add("tpp")-add("d2")-6/csum*add("d1")**2
    mean = 6*add("d1")/csum
    variance_form = sum(c*(p["f"]-mean)**2 for p,c in zip(parts, charges))/6
    assert math.isclose(slack, variance_form, abs_tol=1e-13)
    return {key: add(key) for key in parts[0] if key != "f"} | {
        "slack": slack, "weighted_variance_over_six": variance_form,
        "relative_entropy": add("vacuum_delta_K") - add("vacuum_delta_S"),
    }


def finite_test(charges, bs, cfg):
    length, h, cap = [cfg[key] for key in ("L","finite_step","b_max")]
    d_s, d_e = cfg["absolute_entropy_error"], cfg["Tpp_absolute_error"]
    c = sum(charges)
    assert 0 < h < length and max(bs) <= cap
    center = aggregate(charges, bs, length)
    sm, s0, sp = [aggregate(charges, bs, length+x)["entropy"] for x in (-h,0,h)]
    d1 = (sp-sm)/(2*h)
    d2 = (sp-2*s0+sm)/(h*h)
    floor = length-h
    max_3 = c/3*(cap+1/floor)/floor**2
    max_4 = c/3*(2*(cap+1/floor)**2/floor**2 + 1/floor**4)
    error_1 = d_s/h + max_3*h*h/6
    error_2 = 4*d_s/h**2 + max_4*h*h/12
    estimated = 2*math.pi*center["tpp"] - d2 - 6*d1*d1/c
    bound = 2*math.pi*d_e + error_2 + 6/c*(2*abs(d1)*error_1+error_1**2)
    assert abs(estimated-center["slack"]) <= bound
    m = 2*length*math.pi**2/(math.pi**2+(cap*length)**2)**2
    mean_y = sum(k*b*b for k,b in zip(charges,bs))/c
    y_var = sum(k*(b*b-mean_y)**2 for k,b in zip(charges,bs))
    assert y_var <= (6*max(center["slack"],0)/m**2) + 1e-13
    return {"three_entropy_centers": [sm,s0,sp], "estimated_slack": estimated,
            "worst_error": bound, "lower": estimated-bound, "upper": estimated+bound,
            "sum_weighted_b_squared_variance": y_var,
            "max_weighted_b_squared_variance_from_upper": 6*max(0,estimated+bound)/m**2}


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    cs, length = cfg["central_charges"], cfg["L"]
    cases = cfg["cases_b_equals_pi_T"]
    results = {}
    for name, bs in cases.items():
        values = aggregate(cs, bs, length)
        assert values["relative_entropy"] > 0 and values["slack"] > -1e-14
        report = finite_test(cs, bs, cfg)
        c0 = cs[0]
        assert cs == [c0,c0]
        bmean = 3*values["entropy_current"]/c0
        bspread = math.sqrt(max(0,6*math.pi*values["tpp"]/c0 - bmean*bmean))
        recovered = [bmean-bspread,bmean+bspread]
        assert max(abs(a-b) for a,b in zip(recovered,sorted(bs))) < 1e-12
        results[name] = {"analytic": values, "finite_window": report, "unordered_b_from_currents": recovered}
    a, b = [results[n]["analytic"] for n in ("common","split")]
    assert abs(a["entropy_current"]-b["entropy_current"]) < 1e-14
    assert abs(b["tpp"]/a["tpp"]-1.25) < 1e-14
    # The old quarter-filled bit has canonical ratio 1/3 in the common arm.
    # Detailed-balance jump counts must use conditional, not raw, populations.
    gap = math.log(3)/math.pi
    for name, expected in [("common", [1/3,1/3]), ("split", [1/9,3**(-2/3)])]:
        for b_i, ratio in zip(cases[name], expected):
            upward_to_downward = math.exp(-math.pi*gap/b_i)
            assert abs(upward_to_downward-ratio) < 1e-14
    assert results["split"]["finite_window"]["lower"]>0 and results["common"]["finite_window"]["lower"]<0
    return clean({"models": results, "split_over_common_energy_current": b["tpp"]/a["tpp"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(), indent=2, allow_nan=False)+"\n").encode()
    out = HERE/"results.json"
    if args.check or out.exists():
        if out.read_bytes() != data:
            raise SystemExit("results differ")
    else:
        with out.open("xb") as handle:
            handle.write(data)
    print("2415 main",hashlib.sha256(data).hexdigest()[:12])
