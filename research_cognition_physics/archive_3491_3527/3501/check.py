"""Optically measurable on-site exchange susceptibility of a half-filled Wilson sea."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
P = json.loads((BASE/"inputs.json").read_text("utf8"))


def modes(mass, half_order):
    k = (np.arange(half_order)+.5)*np.pi/half_order
    sx, sy, sz = (np.sin(k)[:,None,None], np.sin(k)[None,:,None], np.sin(k)[None,None,:])
    cx, cy, cz = (np.cos(k)[:,None,None], np.cos(k)[None,:,None], np.cos(k)[None,None,:])
    w = mass+3-cx-cy-cz
    parallel = w*w+sx*sx
    transverse = np.sqrt(sy*sy+sz*sz)
    e = np.sqrt(parallel+transverse*transverse)
    optic = (1-(sx*(cx+w)/e)**2)/(2*e**3)
    mechanical = 2*parallel/e**3
    mixed = (w*cx-sx*sx)/e**3
    return e, np.array([optic, mechanical, mixed]), parallel, transverse


def linear_fit(sea, moments):
    # h=p/g makes both endpoint equations quadratic with the same right side.
    indices = [0,-1]
    quadratics = []
    for i in indices:
        r = sea[i]
        delta = r["bare_M"]/(1+r["m"])-r["bare_epsilon"]
        _, chi, z = moments[i]
        quadratics.append(np.array([1., -2*z, z*z+delta*chi])/delta)
    designs = []
    for h in np.roots(quadratics[0]-quadratics[1]):
        assert abs(h.imag)<1e-12
        h = h.real
        g = math.copysign(math.sqrt(P["empty_stiffness"]/np.polyval(quadratics[0],h)),h)
        designs.append((g,h*g))
    return sorted(designs)


def null_pulse(mass, g, sign, steps):
    cfg = P["null_pulse"]
    sigma, a = cfg["sigma_time"], cfg["peak_A"]
    omega = 2*mass
    half_span = sigma*cfg["tail_sigmas"]
    dt = 2*half_span/steps
    state = np.array([0.,1.],complex)
    for n in range(steps):
        t = -half_span+(n+.5)*dt
        envelope = a*math.exp(-.5*(t/sigma)**2)
        A = envelope*math.cos(omega*t)
        X = sign*envelope*math.sin(omega*t)/abs(g)
        z = mass+1-math.cos(A)
        upper = math.sin(A)+1j*g*X
        E = math.sqrt(z*z+abs(upper)**2)
        Hpsi = np.array([z*state[0]+upper*state[1],upper.conjugate()*state[0]-z*state[1]])
        state = math.cos(E*dt)*state-1j*math.sin(E*dt)/E*Hpsi
    prob = float(abs(state[0])**2)
    return dict(probability_per_spin=prob, total_electron_work_for_two_spins=4*mass*prob)


def independent_curve_test(materials, designs):
    # Use 3496 only for its independently derived straight-link full-sea integral.
    spec = importlib.util.spec_from_file_location("full_sea_3496",BASE.parent/"3496"/"check.py")
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    n = P["certified_order"]
    k = (np.arange(n//2)+0.5)*2*np.pi/n
    y,z = k[:,None],k[None,:]
    rows = []
    for r in materials:
        m = r["m"]
        base, _ = kernel.bulk(n,m,[])
        delta = np.sum(base[1:4])/(1+m)-base[0]
        accum = np.zeros(2)
        for x in k:
            sx = math.sin(x)
            w = m+3-math.cos(x)-np.cos(y)-np.cos(z)
            e = np.sqrt(w*w+sx*sx+np.sin(y)**2+np.sin(z)**2)
            accum += [np.mean(2*(w*w+sx*sx)/e**3),np.mean((w*math.cos(x)-sx*sx)/e**3)]
        chi,born = accum/len(k)
        assert max(abs(chi-r["chi"]),abs(born-r["z"]),abs(delta-r["needed_addition"])) < 2e-9
        rows.append((chi,born,delta))
    def parabola(i,h):
        c,z,d = rows[i]
        return c+(h-z)**2/d
    tests = []
    for g,p in designs:
        h0 = p/g
        edges = [h0-1e-5,h0+1e-5]
        first = [parabola(0,h)-parabola(2,h) for h in edges]
        center = parabola(0,h0)-parabola(1,h0)
        assert min(first)<-1e-7 and max(first)>1e-7 and abs(center)>9e-4
        tests.append(dict(h_interval=edges,light_heavy_at_edges=first,light_middle_at_center=center))
    return tests


def run():
    assert P["empty_stiffness"] == 1
    sea = json.loads((BASE/P["original_sea"]).read_text("utf8"))[-1]["devices"]["one_mass_calibration"]["samples"]
    masses = P["masses"]
    assert [r["m"] for r in sea] == masses
    coarse, fine = P["grid_half_orders"]
    rows = [modes(m,fine) for m in masses]
    means = [np.mean(row[1],axis=(1,2,3)) for row in rows]
    kbox = P["mechanical_box"]
    mu = P["reduced_mechanical_mass"]
    hw = P["finite_probe_displacement"]
    calibrations = linear_fit(sea,means)
    materials, results = [], []
    for m, r, triple in zip(masses,sea,means):
        coarse_mom = np.mean(modes(m,coarse)[1],axis=(1,2,3))
        assert abs(triple[0]-r["bare_epsilon"]) < 1e-8
        materials.append(dict(m=m, electric=float(triple[0]), chi=float(triple[1]),
            z=float(triple[2]), coarse_fine_max=float(max(abs(triple-coarse_mom))),
            needed_addition=r["bare_M"]/(1+m)-r["bare_epsilon"]))
    for g,p in calibrations:
        loaded = []
        for m,r,(optic,chi,z),(e,t,parallel,transverse) in zip(masses,sea,means,rows):
            stiffness = 1-g*g*chi
            charge = p-g*z
            addition = charge**2/stiffness
            speed = r["bare_M"]/(optic+addition)
            frequency = float(math.sqrt(stiffness/mu))
            def kernel(w):
                factor = 1/(1-(w/(2*e))**2)
                return (1-mu*w*w-g*g*np.mean(t[1]*factor),
                        float(p-g*np.mean(t[2]*factor)))
            lo,hi = 0.,frequency*1.001
            assert kernel(hi)[0]<0
            for _ in range(48):
                mid = (lo+hi)/2
                if kernel(mid)[0] > 0:
                    lo = mid
                else:
                    hi = mid
            pole = (lo+hi)/2
            shifted_plus = transverse+g*hw
            shifted_minus = transverse-g*hw
            clamp = hw-g*np.mean(shifted_plus/np.sqrt(parallel+shifted_plus**2)
                                  -shifted_minus/np.sqrt(parallel+shifted_minus**2))
            # Bound all nonuniform polarizations in this specific antiperiodic finite box.
            eb, tb, _, _ = modes(m,kbox["L"]//2)
            uniform_bound = 1-g*g*np.mean(tb[1])
            nonuniform_bound = (1+4*kbox["nearest_neighbor_spring"]*math.sin(math.pi/kbox["L"])**2
                                -g*g*2*np.mean(1/eb))
            loaded.append(dict(m=m,K=stiffness,p_effective=charge,added_electric=addition,
                wave_speed_squared=speed,relative_squared_speed_error=speed/(1+m)-1,
                adiabatic_spring_frequency=frequency,true_clamped_E_pole=pole,
                effective_charge_at_pole=kernel(pole)[1],finite_static_holding_force=clamp,
                box_uniform_margin=uniform_bound,box_nonuniform_margin=nonuniform_bound))
        assert min(x["box_nonuniform_margin"] for x in loaded)>0
        assert max(abs(loaded[i]["relative_squared_speed_error"]) for i in (0,-1))<1e-7
        prob = {}
        for sign in (-1,1):
            prob[str(sign)] = [null_pulse(P["null_pulse"]["m"],g,sign,n)
                               for n in P["null_pulse"]["steps"]]
        results.append(dict(g=g,p=p,loaded=loaded,zero_momentum_null_pulse=prob))
    return dict(original=materials, designs=results,
                three_mass_curve_test=independent_curve_test(materials,calibrations))


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=2e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    result=run()
    path=BASE/"results.json"
    if p.parse_args().check:
        assert close(result,json.loads(path.read_text("utf8"))), "3501 result mismatch"
        print("3501 check passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

