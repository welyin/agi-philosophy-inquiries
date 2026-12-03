"""Forward solutions paid by quantized radiation loads. Reuse the 2610 TOV model."""
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("tov_2610",HERE.parent/"2610/check.py")
tov=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tov)
BASE={"center_start":1e-5,"radii":[.35,.70,1.0]}
LAM=.008
UNIT=.0005
LANES=512


def forward(m,steps):
    energy=m*UNIT
    def solution(alpha):
        return tov.integrate(dict(BASE,central_density=alpha),LAM,steps)[0]
    def output_energy(alpha):
        return alpha*solution(alpha)[-1]["integral_X"]
    lo,hi=.0003,.012
    assert output_energy(lo)<energy<output_energy(hi)
    for _ in range(33):
        mid=(lo+hi)/2
        if output_energy(mid)>energy:
            hi=mid
        else:
            lo=mid
    alpha=(lo+hi)/2
    edges=solution(alpha)
    x,y,k=(np.diff([0.]+[e[key] for e in edges]) for key in
           ("integral_X","integral_Y","r_squared_N_a"))
    assert abs(alpha*x.sum()-energy)<5e-11
    return {"total":energy,"alpha":alpha,"x":x,"y":y,"surface":k}


def rounded_lanes(shares):
    q=LANES*shares
    counts=np.floor(q).astype(int)
    remainder=LANES-int(sum(counts))
    counts[np.argsort(-(q-counts),kind="stable")[:remainder]]+=1
    assert sum(counts)==LANES and np.all(abs(counts/LANES-shares)<1/LANES)
    return counts


def run(steps):
    a,b,c=[forward(k,steps) for k in (16,36,24)]
    coefficients=np.linalg.solve([[a["total"],a["y"].sum()],[b["total"],b["y"].sum()]],
                                 [a["surface"].sum(),b["surface"].sum()])
    assert abs(coefficients[0]-2)<1e-6 and abs(coefficients[1]+LAM/(4*math.pi))<1e-9
    shares=c["x"]/c["x"].sum()
    counts=rounded_lanes(shares)
    prediction=coefficients[0]*c["total"]*shares+coefficients[1]*c["y"]
    finite=coefficients[0]*c["total"]*counts/LANES+coefficients[1]*c["y"]
    tol=abs(coefficients[0])*c["total"]/LANES
    assert np.max(abs(prediction-c["surface"]))<2e-9
    assert np.max(abs(finite-c["surface"]))<tol+2e-9
    return {"paid_quanta_first_second_holdout":[16,36,24],"quantum_in_central_clock_units":UNIT,
            "loads":[v["total"] for v in (a,b,c)],"regular_central_densities":[v["alpha"] for v in (a,b,c)],
            "G_in_simulated_units":coefficients[0]/2,"effective_uniform_vacuum_term":-4*math.pi*coefficients[1],
            "training_total_boundary_responses":[a["surface"].sum(),b["surface"].sum()],
            "third_independent_boundary_differences":list(c["surface"]),
            "third_continuous_optical_weight_prediction":list(prediction),
            "third_finite_router_prediction":list(finite),"finite_router_lanes":counts.tolist(),
            "third_optical_fractions":list(shares),"routing_discretization_bound":tol}


def clean(a):
    if isinstance(a,dict):
        return {k:clean(v) for k,v in a.items()}
    if isinstance(a,list):
        return [clean(x) for x in a]
    return round(float(a),10) if isinstance(a,(float,np.floating)) else a

a=run(72)
b=run(144)
err=max(abs(u-v) for u,v in zip(a["third_independent_boundary_differences"],b["third_independent_boundary_differences"]))
assert err<2e-8
b["withheld_geometry_max_grid_change"]=err
path=HERE/"source_geometry_results.json"
out=clean(b)
if "--check" in sys.argv:
    assert json.loads(path.read_text(encoding="utf-8"))==out
else:
    path.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
print("PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
