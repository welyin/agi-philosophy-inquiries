"""Calibrated finite-slope electric drive on the screened neutral oscillator."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def standing_mode(mass, length, inertia, amplitude, duration, ramp):
    k = 2*math.pi/length
    stiffness = mass*mass+k*k
    omega = math.sqrt(inertia*stiffness)
    x = omega*ramp/2
    sinc = math.sin(x)/x
    work = (mass*amplitude)**2/stiffness * (1-math.cos(omega*duration))*sinc**2
    return omega, work, work/omega


def integrate(mass, length, inertia, amplitude, duration, ramp):
    """Solve Hamilton's equations by Duhamel quadrature over the actual ramps."""
    stiffness = mass*mass+(2*math.pi/length)**2
    omega = math.sqrt(inertia*stiffness)
    nodes, weights = np.polynomial.legendre.leggauss(20)
    phase = 0j
    for a,b,ha,hb in [(0,ramp,0,amplitude),(ramp,duration,amplitude,amplitude),
                       (duration,duration+ramp,amplitude,0)]:
        t = a+(b-a)*(1+nodes)/2
        h = ha+(hb-ha)*(1+nodes)/2
        phase += (b-a)/2 * np.sum(weights*h*np.exp(1j*omega*t))
    return float(inertia*mass**2*abs(phase)**2/2)


def bounds(mlo,mhi,llo,lhi,inertia,hmin,hmax,tlo,thi,rlo,rhi):
    dlo,dhi=mlo*mlo+(2*math.pi/lhi)**2,mhi*mhi+(2*math.pi/llo)**2
    omin,omax=math.sqrt(inertia*dlo),math.sqrt(inertia*dhi)
    phase_lo,phase_hi=omin*tlo,omax*thi
    points=[phase_lo,phase_hi]+[n*math.pi for n in range(8) if phase_lo<=n*math.pi<=phase_hi]
    osc=[1-math.cos(p) for p in points]
    xmin,xmax=omin*rlo/2,omax*rhi/2
    assert 0 < xmin < xmax < math.pi
    lo=(mlo*hmin)**2/dhi*min(osc)*(math.sin(xmax)/xmax)**2
    hi=(mhi*hmax)**2/dlo*max(osc)*(math.sin(xmin)/xmin)**2
    return [lo,hi], [lo/omax,hi/omin]


def compute(cfg):
    length=cfg["ring"]["length"]
    err=cfg["ring"]["length_halfwidth"]
    mlo,mhi=0.990,1.010
    mass=1.0
    h,r=0.8,0.18
    omega0=math.hypot(mass,2*math.pi/length)
    duration=math.pi/omega0
    outputs=[]
    for inertia in (1.0,4.0):
        omega,w,n=standing_mode(mass,length,inertia,h,duration,r)
        direct=integrate(mass,length,inertia,h,duration,r)
        assert abs(w-direct)<3e-13
        wb,nb=bounds(mlo,mhi,length-err,length+err,inertia,h-.01,h+.01,
                     duration-.008,duration+.008,r-.005,r+.005)
        for params in itertools.product((mlo,mhi),(length-err,length+err),
                (h-.01,h+.01),(duration-.008,duration+.008),(r-.005,r+.005)):
            _,wc,nc=standing_mode(params[0],params[1],inertia,*params[2:])
            assert wb[0]-1e-12<=wc<=wb[1]+1e-12 and nb[0]-1e-12<=nc<=nb[1]+1e-12
        outputs.append(dict(kinetic_coefficient=inertia,omega=omega,net_work=w,number=n,
                            no_quanta=math.exp(-n),work_bound=wb,number_bound=nb))
    assert outputs[1]["work_bound"][1]+0.01 < outputs[0]["work_bound"][0]-0.01
    # Unit-normalized external electric profile h*cos and the corresponding scalar displacement.
    stiffness=mass*mass+(2*math.pi/length)**2
    static_energy=h*h*(1-mass*mass/stiffness)/2
    return dict(length=length,source_amplitude=h,ramp_duration=r,hold_parameter=duration,
                rounded_mass_interval=[mlo,mhi],static_source_cost_both=static_energy,branches=outputs)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,abs_tol=2e-12,rel_tol=2e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    f=parser.add_mutually_exclusive_group(required=True)
    f.add_argument("--check",action="store_true")
    f.add_argument("--write",action="store_true")
    args=parser.parse_args()
    values=compute(json.loads((HERE/"inputs.json").read_bytes()))
    target=HERE/"independent_results.json"
    if args.write:
        with target.open("x",encoding="utf8") as output:
            output.write(json.dumps(values,indent=2,allow_nan=False)+"\n")
    else:
        compare(values,json.loads(target.read_bytes()))
        print("3022 independent: full static equivalence, finite drive work and timing bounds verified")
