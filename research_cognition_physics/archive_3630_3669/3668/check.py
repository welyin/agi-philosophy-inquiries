import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "results.json"

def measured(a,b,cfg):
    # Unitless absolute values; integrate the virtual-work fields across the actual annulus.
    points, weights = np.polynomial.legendre.leggauss(24)
    r = (a+b)/2+(b-a)*points/2
    dr = weights*(b-a)/2
    area = np.sum(2*np.pi*r*dr)
    torsion = cfg["elastic_modulus"]*np.sum(2*np.pi*r**3*dr)
    L = cfg["relative_permeability"]*np.sum(dr/(2*np.pi*r))
    return np.array([area,1/L,torsion])


def same_factor(R, x0):
    target = np.arctanh(x0)/x0/R**2
    if target<=1:
        return {}
    left,right = 1e-10,np.nextafter(1.,0.)
    for _ in range(65):
        x = (left+right)/2
        if np.arctanh(x)/x>target:
            right=x
        else:
            left=x
    x = (left+right)/2
    return dict(x=x,factor=R**2*x0/x)


def compute(cfg):
    a,b=cfg["inner"],cfg["outer"]
    init=measured(a,b,cfg)
    S0,diff = b**2+a**2,b**2-a**2
    x0=diff/S0
    rows={}
    for R in cfg["area_ratios"]:
        witness=measured(a*np.sqrt(R),b*np.sqrt(R),cfg)/init
        assert np.allclose(witness,[R,1,R**2])
        # Sweep independent shape and include the optimizer explicitly.
        xs=np.r_[np.linspace(.04,.90,cfg["shape_samples"]),x0]
        S=R*diff/xs
        E=np.arctanh(x0)/np.arctanh(xs)
        T=R*S/S0
        error=np.maximum(abs(np.log(E/R)),abs(np.log(T/R)))
        assert abs(min(error)-abs(np.log(R)))<1e-12
        common=same_factor(R,x0)
        if common:
            s=R*diff/common["x"]
            radii=np.sqrt([(s-R*diff)/2,(s+R*diff)/2])
            ratio=measured(*radii,cfg)/init
            assert np.max(abs(ratio[1:]-common["factor"])) < 1e-8
            common["relative_radii"]=radii.tolist()
        rows[str(R)]=dict(sharp_log_error=min(error),at_similar_section=witness.tolist(),
            signed_amplitudes_at_similarity=((1-witness)/(1+witness)).tolist(),common=common)
    R,E = cfg["heldout_area_and_electrical_ratio"]
    x = np.tanh(np.arctanh(x0)/E)
    total=R*diff/x
    ar,br=np.sqrt([(total-R*diff)/2,(total+R*diff)/2])
    observed=measured(ar,br,cfg)/init
    prediction=R**2*x0/x
    assert np.allclose(observed,[R,E,prediction])
    return dict(holdout=dict(radii=[ar,br], torsional_ratio=prediction, from_radial_integrals=observed.tolist()),reference=init.tolist(),unlimited_radius_expansion_threshold=float(np.sqrt(np.arctanh(x0)/x0)), rows=rows)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
