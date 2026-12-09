"""Direct quadrupole acceleration impulse on specified Kepler flybys."""
from pathlib import Path
import json
import argparse
import math
HERE=Path(__file__).resolve().parent


def run(d):
    mu=d["mu_km3_s2"]
    r0=d["harmonic_reference_radius_km"]
    delta=abs(d["alternative_j2"][0]-d["alternative_j2"][1])
    result={}
    for alt in d["altitudes_km"]:
        for speed in d["asymptotic_speeds_km_s"]:
            rp=d["mean_surface_radius_km"]+alt
            ecc=1+rp*speed**2/mu
            p=rp*(1+ecc)
            h=math.sqrt(mu*p)
            angle=math.acos(-1/ecc)
            integ=((2+ecc**2)*angle + 4*ecc*math.sin(angle)
                   + .5*ecc**2*math.sin(2*angle)) / (h*p**2)
            count=4096
            step=2*angle/count
            check=step*sum((1+ecc*math.cos(-angle+(i+.5)*step))**2 for i in range(count))/(h*p**2)
            assert abs(check/integ-1)<1e-10
            result[f"{alt},{speed}"]={"max_direct_force_accel_m_s2":3e3*mu*r0**2*delta/rp**4,
                 "full_pass_direct_impulse_upper_microm_s":3e9*mu*r0**2*delta*integ,
                 "hyperbolic_eccentricity":ecc}
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    out=run(json.loads((HERE/"flyby_inputs.json").read_text(encoding="utf8")))
    path=HERE/"flyby_results.json"
    if ap.parse_args().check:
        saved=json.loads(path.read_text(encoding="utf8"))
        assert out.keys()==saved.keys()
        assert all(math.isclose(x,saved[k][j],rel_tol=1e-12) for k,row in out.items() for j,x in row.items())
        print("3794 gravitational harmonic flyby direct impulse checked")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
