"""Reconstruct a local geometric response using only the mock shell-exchange menu."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def run():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    r=data["radius"]
    a=data["base_mass"]
    b=data["outgoing_region_mass"]
    c=data["ingoing_region_mass"]
    mstar=data["anchor_mass"]
    m=data["probe_mass"]
    weak=data["weak_step"]
    coefficient=data["twice_G"]/(r-data["twice_G"]*a)

    def collide(x,y):
        return x+y-a-coefficient*(x-a)*(y-a)

    def chi(x,exp):
        return (1-data["twice_G"]*x/r)**exp

    def integrated(x):
        if x==a:
            return 0.
        grid=np.linspace(a,x,data["grid"]+1)
        side=-np.sign(grid-a)
        side[0]=1
        differences=(collide(grid,a+side*weak)-collide(grid,a))/(side*weak)
        assert np.all(differences>0)
        return float(np.sum((1/differences[1:]+1/differences[:-1])*np.diff(grid)/2))

    d=collide(b,c)
    assert b<d<c and b<a<c
    ratio=integrated(m)/integrated(mstar)
    rows=[]
    for power in (1.,1+data["power_excess"]*(data["scale_radius"]/r)**2):
        before,after=chi(a,power),chi(d,power)
        assert np.isclose(before*after,chi(b,power)*chi(c,power))
        predicted=before*(chi(mstar,power)/before)**ratio
        assert abs(predicted-chi(m,power))<2e-7
        rows.append({"power":power,"held_out_direct":round(chi(m,power),8),
                     "inferred":round(predicted,8)})
    faulty=d+data["fake_coefficient"]*(b-a)**2*(c-a)**2
    exact_residual=integrated(d)-integrated(b)-integrated(c)
    bad_residual=integrated(faulty)-integrated(b)-integrated(c)
    assert abs(exact_residual)<1e-7 and abs(bad_residual)>0.001
    return {"round":2766,"mass_after_crossing":round(d,8),
            "two_clock_calibrations":rows,"real_finite_menu_residual":round(exact_residual,8),
            "false_menu_finite_residual":round(bad_residual,8)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        assert out.read_bytes()==payload
    else:
        out.write_bytes(payload)
    print("2766 main",hashlib.sha256(payload).hexdigest()[:12])
