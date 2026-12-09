"""Internally heat-connected clock cells at fixed total entropy; long-wave loading protocols."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def thermal(gap_half, temperature):
    scaled = gap_half/temperature
    return -gap_half*np.tanh(scaled), np.logaddexp(scaled,-scaled)-scaled*np.tanh(scaled)


def equilibrate(gap_half, target):
    lo, hi = .2, 8.
    assert sum(thermal(gap_half,lo)[1])<target<sum(thermal(gap_half,hi)[1])
    for _ in range(60):
        t = (lo+hi)/2
        if sum(thermal(gap_half,t)[1])>target:
            hi=t
        else:
            lo=t
    return (lo+hi)/2


def calc():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    old=json.loads((HERE/cfg["clock"]).read_bytes())
    temp=cfg["temperature"]
    heat=next(row["heat_capacity_one"] for row in old["temperatures"] if row["T"]==temp)
    slope=old["clock_log_slope"]
    phase=cfg["phase"]
    half=math.sqrt(5+4*math.cos(phase))
    _, entropy=thermal(half,temp)
    records=[]
    for pattern in cfg["load_patterns"]:
        a=np.array(pattern)
        expected=-temp*heat*slope**2*sum((a-a.mean())**2)
        def read(x):
            h=np.sqrt(5+4*np.cos(phase+x*a))
            t=equilibrate(h,2*entropy)
            u,s=thermal(h,t)
            return float(sum(u)),t,s
        step=.0005
        curvature=(-read(2*step)[0]+16*read(step)[0]-30*read(0)[0]+16*read(-step)[0]-read(-2*step)[0])/(12*step**2)
        assert abs(expected-curvature)<5e-8
        _,t,s=read(cfg["phase_step"])
        heat_linear=temp*heat*slope*cfg["phase_step"]*(a.mean()-a)
        records.append(dict(pattern=pattern, energy_curvature=curvature, predicted=expected,
                            final_common_temperature=t, entropy_transfers=(s-entropy).tolist(),
                            heat_received_first_order=heat_linear.tolist()))
    rows=[]
    softening=temp*heat*slope*slope
    for length in cfg["boxes"]:
        lap=4*math.sin(math.pi/length)**2
        gamma=cfg["heat_diffusivity"]*lap
        frozen=cfg["relation_stiffness"]*lap
        inertia=cfg["relation_inertia"]
        p=np.roots([inertia,inertia*gamma,frozen,gamma*(frozen-softening)])
        rate=float(max(p.real))
        assert (rate>0)==(frozen<softening)
        # Independently build Newton's equation and the time evolution of the entropy force.
        dynamical=np.array([[0.,1.,0.],[-frozen/inertia,0.,1./inertia],[gamma*softening,0.,-gamma]])
        assert np.max(np.abs(np.sort_complex(p)-np.sort_complex(np.linalg.eigvals(dynamical))))<1e-10
        omega=math.sqrt(frozen/inertia)
        correction=-softening*gamma/(gamma-1j*omega)
        rows.append(dict(length=length, frozen=frozen, relaxed=frozen-softening, heat_rate=gamma,
                         largest_growth_rate=rate, response_real_at_frozen_wave=frozen+correction.real,
                         response_imag_at_frozen_wave=correction.imag))
    return dict(softening_per_site=softening, entropy_experiments=records, spatial_modes=rows)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=4e-8)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data=calc()
    out=HERE/"results.json"
    if ap.parse_args().check:
        assert close(data,json.loads(out.read_bytes()))
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps(data))
