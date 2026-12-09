"""Breather fusion, motion, and which extra collision phases see only total momentum."""
import argparse
import cmath
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def phase_block(theta, angle):
    sh = cmath.sinh(theta)
    s = math.sin(angle)
    return (sh + 1j*s)/(sh - 1j*s)


def solve(fun, low, high):
    assert fun(low) < 0 < fun(high)
    for _ in range(80):
        mid = (low + high)/2
        if fun(mid) < 0:
            low = mid
        else:
            high = mid
    return (low + high)/2


def predict():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    x = math.acos(cfg['m2_over_m1']/2)
    m1 = cfg['m1']
    mass = lambda n: m1*math.sin(n*x)/math.sin(x)
    eta = cfg['calibrator_rapidity']
    def charge(s,n):
        return m1**s * math.sin(n*s*x)/math.sin(s*x)
    def response(a,b,t1,t2,s,coupling):
        return -coupling*s*charge(s,a)*charge(s,b)*math.cosh(s*(t1-t2))/(mass(a)*math.cosh(t1))
    target = cfg['excess_probe_shift_rest_B1']
    couplings = {s: target/response(1,1,eta,0,s,1) for s in (1,3)}
    rows = []
    for n in (1,2,3,4):
        center = .3
        shifts = [1j*x*(n-1-2*j) for j in range(n)]
        for s in couplings:
            assert abs(sum(cmath.exp(s*(center+h)) for h in shifts)*m1**s
                       - charge(s,n)*math.exp(s*center)) < 1e-12
        rows.append(dict(n=n,mass=mass(n),defect=n*m1-mass(n),
                         shift_spin1=response(1,n,eta,0,1,couplings[1]),
                         shift_spin3=response(1,n,eta,0,3,couplings[3])))
    # Equal total target energy for two independent input species.
    E = cfg['equal_energy']
    v = cfg['moving_probe_velocity']
    targets = []
    for n in (1,3):
        p = math.sqrt(E**2-mass(n)**2)
        dy = math.asinh(p / mass(n))
        # Signed transmission order stays fixed; use a target moving toward the probe.
        for v_probe in (0,v):
            dx = response(1,n,math.atanh(v_probe),-dy,1,couplings[1])
            assert abs(dx+couplings[1]*(E+v_probe*p))<1e-12
            targets.append(dict(n=n, probe_speed=v_probe, incoming_target_momentum=-p,
                                excess_displacement=dx))
    # Independent COM-ring prediction. Vacuum-subtracted asymptotic quantization.
    def ring(p, length, t):
        ma, mb = mass(1),mass(2)
        ea,eb = math.hypot(ma,p),math.hypot(mb,p)
        th = math.asinh(p/ma) + math.asinh(p/mb)
        sin_angles = [math.sin(x),math.sin(3*x)]
        phase = sum(2*math.atan2(h,math.sinh(th)) for h in sin_angles)
        deriv = -sum(2*h*math.cosh(th)/(math.sinh(th)**2+h*h) for h in sin_angles)
        assert abs(cmath.exp(1j*phase) -
                   phase_block(th+1j*x,2*x)*phase_block(th-1j*x,2*x)) < 3e-12
        de = p/ea + p/eb
        dp = length+deriv*(1/ea+1/eb)+t*(ea+eb+p*de)
        return p*(length+t*(ea+eb))+phase-2*math.pi*cfg['ring_mode'],ea+eb,p*de/dp
    ring_rows = []
    def level(length,t):
        p = solve(lambda p:ring(p,length,t)[0],.05,3)
        _,energy,stress=ring(p,length,t)
        return p,energy,stress
    L = cfg['ring_length']
    for t in (0,couplings[1]):
        p,energy,pressure = level(L,t)
        step = .001
        assert abs(pressure-(level(L-step,t)[1]-level(L+step,t)[1])/(2*step)) < 1e-9
        assert abs(level(L+t*energy,0)[1]-energy)<1e-12
        ring_rows.append(dict(t=t,p=p,energy=energy,pressure=pressure))
    nr = []
    for a in cfg['approach_x']:
        ratio = math.sin(3*a)/math.sin(a)
        defect = 3-ratio
        u = cfg['rapidity_difference_test']
        # Scale velocity as 1/a so the nonrelativistic relative wave number stays finite.
        sg = phase_block(a*u,2*a)
        ll = (u+2j)/(u-2j)
        nr.append(dict(x=a, normalized_trimer_binding=defect/(4*a*a),
                       difference_from_contact_phase=abs(sg-ll)))
    py = cfg['transverse_source_momentum']
    ey = math.hypot(1,py)
    sep = 2*math.sqrt((ey*math.cosh(eta))**2-1)
    grouped = 2*ey*math.sinh(eta)
    assert sep > grouped
    return dict(x=x, mass_and_extra_shift=rows, couplings=couplings,
                equal_energy_tests=targets, zero_total_momentum_ring=ring_rows,
                nonrelativistic_limit=nr, transverse_invariant_area=dict(
                    separately=sep, grouped=grouped, mismatch=sep-grouped))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=json.loads(json.dumps(predict()))
    path=HERE/'results.json'
    if args.check:
        def verify(x,y):
            if isinstance(x,dict):
                assert x.keys()==y.keys()
                for k in x:
                    verify(x[k],y[k])
            elif isinstance(x,list):
                assert len(x)==len(y)
                for a,b in zip(x,y):
                    verify(a,b)
            else:
                assert math.isclose(x,y,abs_tol=1e-11,rel_tol=1e-10)
        verify(data,json.loads(path.read_bytes()))
        print('3549 fused phase, ring stress and transverse witness verified')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(data,indent=2)+'\n')
