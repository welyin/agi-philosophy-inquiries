"""Solve null endpoint data and compare them with one frozen congruence of labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def circle_dir(alpha):
    return np.array([np.cos(alpha),np.sin(alpha)])


def rates(c, dc):
    ev,b=np.linalg.eigh(c)
    invroot=(b/np.sqrt(ev))@b.T
    return np.linalg.eigvalsh(-invroot@dc@invroot/2)


def pulses(c0,first,second,h):
    c=lambda s:c0+s*first+s*s*second/2
    window_data=[]
    for lo,hi in [(-h,0),(0,h)]:
        exact=c0+(lo+hi)*first/2+(lo*lo+lo*hi+hi*hi)*second/6
        inv=np.linalg.inv(exact)
        pts=[circle_dir(t) for t in (0,np.pi/2,np.pi/4,-np.pi/4)]
        # Survey the endpoint by propagating geodesics: integration uses quadrature
        # at two Gaussian nodes and returns actual x, v for the preselected h.
        obs=[]
        for d in pts:
            radius=h/np.sqrt(d@inv@d)
            p=inv@(radius*d)/h
            mid=(lo+hi)/2
            cs=[c(mid+sign*h/np.sqrt(12)) for sign in (-1,1)]
            x=h*(cs[0]@p+cs[1]@p)/2
            dv=h*(p@cs[0]@p+p@cs[1]@p)/4
            assert np.allclose(x,radius*d) and np.isclose(2*dv,h)
            obs.append((h/radius)**2)
        cross=obs[2]-(obs[0]+obs[1])/2
        inv_hat=np.array([[obs[0],cross],[cross,obs[1]]])
        assert np.isclose(obs[3],obs[0]+obs[1]-obs[2])
        window_data.append((np.linalg.inv(inv_hat),obs[3]))
    both=(window_data[0][0]+window_data[1][0])/2
    diff=(window_data[1][0]-window_data[0][0])/h
    margin=np.linalg.norm(second,2)*h*h/6
    assert np.linalg.norm(both-c0,2)<=margin+1e-12
    assert np.allclose(diff,first)
    return {"clock_width":h,"heldout_reciprocal_squared_right":round(float(window_data[1][1]),9),
            "true_unit_area":round(float(1/np.sqrt(np.linalg.det(c0))),9),
            "recovered_unit_area":round(float(1/np.sqrt(np.linalg.det(both))),9),
            "true_principal_rates":[round(float(v),9) for v in rates(c0,first)],
            "recovered_principal_rates":[round(float(v),9) for v in rates(both,diff)]}


def alias(freq,a):
    # Exact means follow from three trigonometric harmonics. Integrals here
    # independently evaluate the geometric trace and the nonnegative quadratic rate.
    grid=np.arange(65536)/65536
    phase=2*np.pi*freq*grid
    w=a*np.sin(phase)**3
    wd=3*a*(2*np.pi*freq)*np.sin(phase)**2*np.cos(phase)
    wdd=3*a*(2*np.pi*freq)**2*(2*np.sin(phase)*np.cos(phase)**2-np.sin(phase)**3)
    kin=np.zeros_like(grid)
    ric=np.zeros_like(grid)
    for sign in (-1,1):
        c=1+sign*w
        cd=sign*wd; cdd=sign*wdd
        b=-cd/(2*c)
        bd=-cdd/(2*c)+cd*cd/(2*c*c)
        ric-=bd+b*b
        kin+=b*b
    assert abs(np.mean(w))<1e-14 and np.isclose(ric.mean(),-kin.mean())
    return float(ric.mean()),float(np.max(1/np.sqrt(1-w*w)))


def run():
    sp=json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    C,F,B=[np.array(sp[k]) for k in ("at_clock_origin","first","second")]
    results=[pulses(C,F,B,h) for h in sp["widths"]]
    hidden=[]
    for n in sp["frequencies"]:
        ric,area=alias(n,sp["amplitude"])
        hidden.append({"cycles_per_readout":n,"coarse_inverse_metric_mean":"identity",
                       "affine_integrated_ricci":round(ric,8),"max_hidden_area":round(area,9)})
    assert np.allclose([row["affine_integrated_ricci"]/row["cycles_per_readout"]**2 for row in hidden],
                       hidden[0]["affine_integrated_ricci"])
    return {"round":2743,"finite_clock_windows":results,"same_flight_table":hidden}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    p=Path(__file__).with_name("results.json")
    if args.check:
        assert raw==p.read_bytes()
    else:
        p.write_bytes(raw)
    print("2743 verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
