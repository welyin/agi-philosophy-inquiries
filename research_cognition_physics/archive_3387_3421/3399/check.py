"""Tag-resolved source matrix on an actual loop and the temporal two-carrier threshold."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def ring(kappa, count):
    angle = (np.arange(2048) + .5) * (2*np.pi/2048)
    a = 1-4*kappa**2+2*kappa**4
    b = 2*kappa**4
    r = b/a
    s = np.log1p(-r*np.cos(angle))
    weights = np.exp(-count*s)
    weights /= weights.sum()
    first = r*np.sin(angle)/(1-r*np.cos(angle))
    second = (r*np.cos(angle)-r*r)/(1-r*np.cos(angle))**2
    mean_second = float(weights @ second)
    score_variance = float(weights @ first**2)
    assert abs(mean_second-count*score_variance) < 1e-16
    h, j = CFG["finite_angles"]
    def gamma(source1, source2, same):
        def move(t):
            return np.log1p(-r*np.cos(angle+t))-s
        increment = move(source1+source2) if same else move(source1)+move(source2)
        return -math.log1p(float(weights @ np.expm1(-increment)))
    def mixed(same):
        return gamma(h,j,same)-gamma(h,0,same)-gamma(0,j,same)
    return {"flavors":count,"same_flavor_curvature":(count-1)*score_variance,
            "different_flavors_curvature":-score_variance,
            "same_flavor_finite_exchange_work":mixed(True),
            "different_flavors_finite_exchange_work":mixed(False)}


def ordered_current(kappa, mesh):
    p = np.ix_(*[np.arange(mesh)*2*np.pi/mesh]*3)
    k = CFG["spatial_momentum"]
    def energy(shift):
        return np.arccosh(1/(2*kappa) - np.cos(p[0]+shift) - np.cos(p[1])-np.cos(p[2]))
    a, b = energy(k/2), energy(-k/2)
    w = np.sin(p[2])**2/(np.sinh(a)*np.sinh(b))
    reads = []
    for n in CFG["time_lags"]:
        value = w*np.exp(-(a+b)*n)
        reads.append({"time":n, "absolute_current_response":float(value.mean()),
                      "next_to_current":float((value*np.exp(-a-b)).mean()/value.mean())})
    return reads


def evaluate():
    k = CFG["kappa"]
    m = math.acosh(1/(2*k)-3)
    gauge = json.loads((HERE/CFG["previous_pole"]).read_text(encoding="utf8"))
    pole = next(x["pole_energy"] for x in gauge["quadratures"]["96"]
                if x["direction"]=="axis" and x["momentum"]==CFG["spatial_momentum"])
    return {"rings":[ring(k,n) for n in CFG["flavors"]], "single_free_mass":m,
            "finite_flavor_threshold_lower_bound":2*m,
            "ordered_current_ratio_upper":math.exp(-2*m),
            "ordered_magnetic_asymptotic_ratio":math.exp(-pole),
            "current_grids":{str(g):ordered_current(k,g) for g in CFG["quadratures"]}}


def match(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(match(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(match(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-10,abs_tol=1e-18)


if __name__ == "__main__":
    result=evaluate()
    file=HERE/"results.json"
    if "--check" in sys.argv:
        assert match(result,json.loads(file.read_text(encoding="utf8")))
        print("Tag exchange, closed return budget, time threshold and field ratio verified.")
    else:
        file.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
