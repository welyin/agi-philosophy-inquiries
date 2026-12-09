"""Winding-dependent, finite time response of two neutral loops and one joined loop."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def modes(n,m,a):
    k=2/a*np.sin(np.pi*np.arange(n)/n)
    return k*k,np.hypot(k,m)


def inertia(n,m,a,rate):
    _,w=modes(n,m,a)
    return float(np.sum(m**4/(8*w**3*(w*w+rate**2/4))))


def switch_difference(n,m,a,rate):
    return inertia(2*n,m,a,rate)-2*inertia(n,m,a,rate)


def endpoint_force(n,m,a,rate,T,amplitude,steps):
    # The exact constant-M substep matrix is applied to each real physical mode.
    k2,w=modes(n,m,a)
    covq,covp,cross=1/(2*w),w/2,np.zeros(n)
    dt=T/steps
    cut=math.exp(-rate*T)
    for j in range(steps):
        t=(j+.5)*dt-T
        s=amplitude*(math.exp(rate*t)-cut)/(1-cut)
        inv=math.exp(-s)
        ws=np.sqrt(m*m+inv*inv*k2)
        u=np.cos(ws*dt)
        x=inv*np.sin(ws*dt)/ws
        y=-ws*np.sin(ws*dt)/inv
        covq,covp,cross=(u*u*covq+2*u*x*cross+x*x*covp,
                y*y*covq+2*y*u*cross+u*u*covp,u*y*covq+(u*u+x*y)*cross+x*u*covp)
    assert np.max(abs(covq*covp-cross**2-.25))<1e-10
    inv=math.exp(-amplitude);ws=np.sqrt(m*m+inv**2*k2)
    # Subtract the vacuum force of this same topology in quasistatic equilibrium.
    return float(np.sum((-inv*(covp-ws/(2*inv))+
                    (m*m/inv-k2*inv)*(covq-inv/(2*ws)))/2))


def ramp_comparison(n,m,a,rate,T,A,steps):
    def response(size):
        forward=endpoint_force(size,m,a,rate,T,A,steps)
        reverse=endpoint_force(size,m,a,rate,T,-A,steps)
        return (forward-reverse)/(2*A*rate*rate)
    return response(2*n)-2*response(n)


def compute(c):
    n,m,a=c["base_cells"],c["mass"],c["cell_length"]
    rates=[0,*c["laplace_frequencies"]]
    rows={str(N):[switch_difference(N,m,a,r) for r in rates] for N in [n,*c["other_cell_counts"]]}
    direct=rows[str(n)]
    assert direct[0]<direct[1]<direct[2]<0
    assert all(abs(x[0])>=abs(rows["24"][0]) for x in rows.values())
    # Explicitly compare a cyclic graph adjacency construction to discrete Fourier momenta.
    for N in (n,2*n):
        shift=np.roll(np.eye(N),1,axis=0)
        D=m*m*np.eye(N)+(2*np.eye(N)-shift-shift.T)/a**2
        spectrum=np.linalg.eigvalsh(D)
        for r in rates:
            np.testing.assert_allclose(sum(m**4/(8*spectrum**1.5*(spectrum+r*r/4))),inertia(N,m,a,r))
    finite={}
    for A in c["strain_amplitudes"]:
        for steps in c["ramp_steps"]:
            vals=[ramp_comparison(n,m,a,r,c["ramp_duration"],A,steps) for r in rates[1:]]
            finite[f"{A}/{steps}"]=vals
    small=finite[f"{c['strain_amplitudes'][-1]}/{c['ramp_steps'][-1]}"]
    assert max(abs(np.array(small)-direct[1:]))<.0001
    # Worst-case error on the ideal, infinitesimal causal integral from starting a smooth ramp at -T.
    startup_bounds=[]
    for rate in rates[1:]:
        amp=math.exp(-rate*c["ramp_duration"])
        weight=0.
        for N,count in [(2*n,1),(n,2)]:
            _,w=modes(N,m,a)
            weight+=count*np.sum(m**4/(2*w**2))
        startup_bounds.append(float(2*weight*amp*(c["ramp_duration"]+1/rate)/(rate**2*(1-amp))))
    # Each topology readout includes the entire parallel rig; its single quoted error is total.
    diff=direct[2]-direct[1]
    assert diff>4*c["observable_error_each_topology_inertia"]
    return dict(base_topology_inertias={str(r):[2*inertia(n,m,a,r),inertia(2*n,m,a,r)] for r in rates},
                joined_minus_separate=rows,frequency_double_difference=diff,
                linear_ramp_startup_bound=startup_bounds,finite_amplitude_readouts=finite)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=5e-9,atol=2e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=parser.parse_args()
    out=compute(json.loads((HERE/"inputs.json").read_bytes()))
    target=HERE/"results.json"
    if args.write:
        with target.open("x",encoding="utf8") as f:
            f.write(json.dumps(out,indent=2,allow_nan=False)+"\n")
    else:
        compare(out,json.loads(target.read_bytes()))
        print("3031: local graph, winding signs, finite-time topology inertia difference checked")
