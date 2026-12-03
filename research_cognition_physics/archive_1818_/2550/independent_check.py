"""Sharp finite-window concentration cost for a measured scalar horizon trace."""
import argparse
import hashlib
import json
import math
from pathlib import Path


RESULTS = Path(__file__).with_name("independent_results.json")


def pieces(z):
    w = z*math.tan(z)
    cross = math.sin(2*z)/(2*z)
    inside = 1+cross
    outside = math.cos(z)**2/w
    gradient = z*z*(1-cross) + w*w*outside
    return w, inside, outside, gradient


def sharp(eps):
    if eps == 0:
        return {"leakage": 0, "gradient_tau2": round(math.pi**2, 10),
                "linear_coefficient": round(2*math.pi, 10)}
    lo, hi = 0., math.pi/2
    for _ in range(100):
        z = (lo+hi)/2
        w, inside, outside, _ = pieces(z)
        if outside/(inside+outside) > eps:
            lo=z
        else:
            hi=z
    z=(lo+hi)/2
    w, inside, outside, gradient = pieces(z)
    cost=4*(z*z-(z*z+w*w)*eps)
    assert abs(outside/(inside+outside) - eps) < 2e-14
    assert abs(cost-4*gradient/(inside+outside)) < 3e-13
    assert abs(z*math.sin(z)-w*math.cos(z)) < 1e-14
    return {"leakage":eps,"z":round(z,10),"kappa_tau_over_two":round(w,10),
            "gradient_tau2":round(cost,10),"linear_coefficient":round(2*math.sqrt(cost),10)}


def calculate():
    rows=[sharp(e) for e in (0.,0.01,0.05,0.1,0.25,0.5,0.9)]
    assert all(a["gradient_tau2"] > b["gradient_tau2"] for a,b in zip(rows, rows[1:]))
    return {"sharp_window_bounds":rows,"example_m_abs":2,"example_tau":3,
            "max_abs_J_when_D_is_one_and_leakage_0.05":round(6/rows[2]["linear_coefficient"],9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(calculate(),sort_keys=True,indent=2,ensure_ascii=False)+"\n"
    if args.check:
        if RESULTS.read_text(encoding="utf-8")!=data:
            raise SystemExit("stored results differ")
    else:
        RESULTS.write_bytes(data.encode("utf-8"))
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
