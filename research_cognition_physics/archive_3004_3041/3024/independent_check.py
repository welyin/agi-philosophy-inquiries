"""Cross-check the ring stretch and resolve a force at twice the source wave number."""
import argparse
import json
from math import ceil, cos, hypot, pi, sin, sqrt
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def evolve_ramp(k, m, stretch, duration, steps):
    def rhs(t, v):
        a = 1 + (stretch-1)*sin(pi*t/(2*duration))**2
        return np.array([v[1], -(k*k+(m*a)**2)*v[0]])
    v = np.eye(2)
    dt = duration/steps
    for j in range(steps):
        t = j*dt
        k1 = rhs(t, v)
        k2 = rhs(t+dt/2, v+dt*k1/2)
        k3 = rhs(t+dt/2, v+dt*k2/2)
        k4 = rhs(t+dt, v+dt*k3)
        v += (dt/6)*(k1+2*k2+2*k3+k4)
    np.testing.assert_allclose(np.linalg.det(v), 1, atol=4e-12, rtol=0)
    return v


def local_moments(length, a, m, M, wait):
    k = 2*pi/length
    w = hypot(k, m*a)
    ph = w*wait/a
    s = np.array([[cos(ph), sin(ph)/w], [-w*sin(ph), cos(ph)]])
    q2, qp, p2 = (s@M@s.T)[(0, 0, 1), (0, 1, 1)]
    phase = np.arange(64)*(2*pi/64)
    f = sqrt(2/length)*np.cos(phase)
    fx = -k*sqrt(2/length)*np.sin(phase)/a
    Txx = ((p2/a**2-m*m*q2)*f*f+q2*fx*fx)/2
    mom = -qp*f*fx/a
    energy = ((p2/a**2+m*m*q2)*f*f+q2*fx*fx)/2
    outline = a*length
    return np.array([
        outline*np.mean(energy), outline*np.mean(Txx),
        outline*np.mean(np.cos(2*phase)*Txx),
        outline*np.mean(np.sin(2*phase)*mom),
        outline*np.mean(np.cos(2*phase)*q2*f*f)*(2*k/a)**2])


def read_window(length, a, m, M, center, width):
    nodes, weights = np.polynomial.legendre.leggauss(32)
    avg = weights @ np.array([local_moments(length, a, m, M, center+width*x/2)
                              for x in nodes])/2
    begin = local_moments(length, a, m, M, center-width/2)
    end = local_moments(length, a, m, M, center+width/2)
    momentum_ticket = (end[3]-begin[3])/(width*4*pi/(length*a))
    np.testing.assert_allclose(momentum_ticket, avg[2], atol=2e-14)
    return dict(time=center, width=width, energy=avg[0], integrated_uniform_stress=avg[1],
                harmonic_force=avg[2], impulse=width*avg[2], endpoint_read=momentum_ticket,
                momentum_start=begin[3], momentum_end=end[3],
                competitor_extra_force_at_lambda_one=avg[4])


def cosine_box(lo, hi):
    extrema = [cos(lo),cos(hi)]
    extrema.extend(cos(j*pi) for j in range(ceil(lo/pi), int(hi/pi)+1))
    return min(extrema), max(extrema)


def weak_certified_window(src, old, center, width):
    m0,m1 = old["invariant_mass"]
    w0,w1 = old["omega_n"]
    s = src["mode_readout"]
    h,dh = s["drive_h"], s["drive_h_halfwidth"]
    tau,dt = s["pulse_duration"],s["pulse_duration_halfwidth"]
    t0,t1 = center-s["elapsed_halfwidth"],center+s["elapsed_halfwidth"]
    sinc = lambda x: sin(x)/x
    E0 = .5*((h-dh)*m0*(tau-dt)*sinc(w1*(tau+dt)/2))**2
    E1 = .5*((h+dh)*m1*(tau+dt)*sinc(w0*(tau-dt)/2))**2
    z = cosine_box(2*w0*(t0+(tau-dt)/2),2*w1*(t1+(tau+dt)/2))
    vals = [e*c*g/2 for e in (E0,E1) for c in z
            for g in (sinc(w0*width),sinc(w1*width))]
    return [min(vals),max(vals)]


def run():
    root = BASE.parent
    cfg = json.loads((BASE/"inputs.json").read_bytes())
    src = json.loads((root/"3022"/"inputs.json").read_bytes())
    old = json.loads((root/"3022"/"results.json").read_bytes())["training_inference"]
    strong = json.loads((root/"3022"/"independent_results.json").read_bytes())["branches"][0]
    L, m = src["ring"]["length"], 1.
    k = 2*pi/L
    w = hypot(m,k)
    h = src["mode_readout"]["drive_h"]
    tau = src["mode_readout"]["pulse_duration"]
    pulse = h*m*np.array([(1-cos(w*tau))/w**2, sin(w*tau)/w])
    M = np.outer(pulse,pulse)
    weak = []
    for t in (1., 2.3):
        row = read_window(L,1,m,M,t,.4)
        E = row["energy"]
        expected = .5*E*cos(2*w*(t+tau/2))*sin(w*.4)/(w*.4)
        np.testing.assert_allclose(row["harmonic_force"],expected,rtol=1e-12)
        row["old_source_window"] = weak_certified_window(src,old,t,.4)
        weak.append(row)
    assert weak[0]["old_source_window"][1]<-.006 and weak[1]["old_source_window"][0]>.006
    a = cfg["final_scale"]
    T = cfg["conformal_duration"]
    prop = evolve_ramp(k,m,a,T,1024)
    n = strong["number"]
    initial = {"q":np.diag([2*n/w,0]),"p":np.diag([0,2*n*w])}
    initial["scrambled"] = (initial["q"]+initial["p"])/2
    strong_checks = {}
    for name,start in initial.items():
        final = prop@start@prop.T
        strong_checks[name] = [read_window(L,a,m,final,t,.4) for t in (1.,2.3)]
    contrast = (strong_checks["p"][0]["energy"]-strong_checks["q"][0]["energy"])
    assert abs(contrast)>.04
    return dict(weak_signed_windows=weak, finite_stretch_delta_energy_p_minus_q=contrast,
                final_stretch_local_windows=strong_checks)


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key,val in a.items():
            verify(val,b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for left,right in zip(a,b):
            verify(left,right)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-10,atol=1e-12)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    opts=parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--write",action="store_true")
    opts.add_argument("--check",action="store_true")
    flags=parser.parse_args()
    answer=run()
    target=BASE/"independent_results.json"
    if flags.write:
        with target.open("x",encoding="utf8") as f:
            json.dump(answer,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        verify(answer,json.loads(target.read_bytes()))
        print("3024 independent: finite stretch, local stress, momentum flux and bounded windows verified")
