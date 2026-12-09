"""Windowed two-dimensional retarded response before arrival of the shear branch."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT="results.json"


def compute(c):
    old=json.loads((HERE/c["ground_state"]).read_bytes())
    a,A,B=[old[k] for k in ("selected_spacing_in_s","A","B")]
    mass=c["mass"]
    ct=a*np.sqrt(.75*A/mass)
    cl=a*np.sqrt((2.25*A+9*B)/mass)
    w=c["source_radius_over_R"]+c["receiver_radius_over_R"]
    tlo,thi=c["lag_times_in_R_over_cl"]
    rlo,rhi=1-w,1+w
    assert rhi<tlo<thi<rlo*cl/ct
    lmin=np.sqrt(tlo**2-rhi**2)
    sinesq=(w/rlo)**2
    signed_upper=-(1-2*sinesq)*lmin/rhi**2+sinesq/lmin
    assert signed_upper<0
    def between(x,y,time):
        rr=x*x+y*y
        l=np.sqrt(time*time-rr)
        slow_tangent=-l/rr
        fast_radial=1/l-slow_tangent
        return slow_tangent+(fast_radial-slow_tangent)*y*y/rr
    # Two finite, normalized, nonnegative, compact disk weightings.
    # Discrete quadrature is illustrative; signed_upper is uniform over the disks.
    weights,coords=[],[]
    count=c["sample_radial"]
    for ir in range(count):
        radius=(ir+.5)/count
        for j in range(12):
            angle=2*np.pi*j/12+ir*.03
            coords.append(radius*np.array([np.cos(angle),np.sin(angle)]))
            weights.append(radius*np.exp(-1/(1-radius**2)))
    weights=np.array(weights)/sum(weights)
    coords=np.array(coords)
    dx=np.array([1.,0.])+c["receiver_radius_over_R"]*coords[:,None,:]-c["source_radius_over_R"]*coords[None,:,:]
    windows={}
    for tt in np.linspace(tlo,thi,5):
        vals=between(dx[:,:,0],dx[:,:,1],tt)
        avg=weights @ vals @ weights
        assert vals.max()<=signed_upper
        windows[f"{tt:.2f}"]=dict(disk_average=avg,point_value=between(1.,0.,tt))
    return dict(cL=cl,cT=ct,slow_over_fast_arrival_time=cl/ct,
                normalization="values multiply 1/(2*pi*rho*cL*R)",
                uniform_upper=signed_upper,solenoidal_source_response_in_window=0,
                windows=windows)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    elif isinstance(actual, str):
        assert actual == saved
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
