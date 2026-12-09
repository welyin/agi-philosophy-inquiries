"""Acoustic symbol from the exact local ground energy, with present-space wavevectors."""
import json
import sys
from pathlib import Path

import numpy as np

from certificate import axis_ratio_bounds

HERE=Path(__file__).resolve().parent
OUTPUT="results.json"


def compute(cfg):
    original=json.loads((HERE/cfg["equilibrium"]).read_bytes())
    a=original["selected_spacing_in_s"]
    omega=np.sqrt(np.e)
    m=cfg["release_mass"]
    theta=np.arange(6)*np.pi/3
    dirs=np.array([np.cos(theta),np.sin(theta)]).T
    records={}
    for eta in cfg["prestrains"]:
        d=a*dirs@np.diag(np.exp([eta,-eta]))
        r=np.linalg.norm(d,axis=1)
        n=d/r[:,None]
        u=omega**2*r*r*np.exp(-r*r)
        du=2*u*(1/r-r)
        ddu=u*((2/r-2*r)**2-2/r**2-2)
        t=omega*np.exp(-4*r*r)
        det=np.sqrt(1+4*sum(u))
        radial=t*(64*r*r-8)-ddu/det
        traction=(-8*r*t-du/det)/r
        cross=2/det**3
        def symbol(v):
            k=d@v
            mat=np.eye(2)*np.sum(k*k*traction)
            mat+=n.T@((k*k*(radial-traction))[:,None]*n)
            w=n.T@(du*k)
            return (mat+cross*np.outer(w,w))/m
        readings={}
        for deg in cfg["directions_deg"]:
            v=np.array([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))])
            q=symbol(v)
            c2=np.linalg.eigvalsh(q)
            assert min(c2)>0
            readings[str(deg)]=dict(slow_speed=np.sqrt(c2[0]),fast_speed=np.sqrt(c2[1]),
                  squared_speed_ratio=c2[1]/c2[0],normalized_determinant=np.prod(c2)/sum(c2)**2)
        # Homogeneity gives the full angular symbol from exactly three matrices.
        xx,yy=symbol([1,0]),symbol([0,1])
        xy=symbol([1,1])-xx-yy
        angular_lipschitz=np.linalg.norm(xx-yy,2)+np.linalg.norm(xy,2)
        norm_grid=512
        ang=np.arange(norm_grid)*np.pi/norm_grid
        values=[np.linalg.eigvalsh(symbol([np.cos(w),np.sin(w)]))[0] for w in ang]
        lower=min(values)-angular_lipschitz*np.pi/(2*norm_grid)
        assert lower>0
        # For the three positive lattice edges the absolute sine weights obey
        # triangle inequalities. No squared weight exceeds 2/3 of their sum.
        pair_h=[np.eye(2)*p+(l-p)*np.outer(nj,nj)
                for p,l,nj in zip(traction[:3],radial[:3],n[:3])]
        finite_stability=min(np.linalg.eigvalsh((2*x+y)/3)[0]
            for i,x in enumerate(pair_h) for j,y in enumerate(pair_h) if i!=j)
        assert finite_stability>0
        records[str(eta)]=dict(rays=readings,all_direction_positive_lower=lower,
             finite_bloch_stability_per_weight=finite_stability,
             geometric_prestress_over_length=traction.tolist())
    bounds=axis_ratio_bounds()
    assert bounds["along_x_squared_fast_over_slow"][1]<bounds["along_y_squared_fast_over_slow"][0] or (
        bounds["along_y_squared_fast_over_slow"][1]<bounds["along_x_squared_fast_over_slow"][0])
    return dict(samples=records,interval_certificate=bounds)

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
