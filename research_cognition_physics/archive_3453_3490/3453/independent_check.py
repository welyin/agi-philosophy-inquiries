"""Fixed-total pump occupations: finite real-space sea, lower bound and return work."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


BASE = Path(__file__).resolve().parent


def build(shape, angle):
    volume = math.prod(shape)
    sites = np.asarray(list(np.ndindex(shape)))
    parity = (-1.)**sites.sum(axis=1)
    kinetic = np.zeros((volume,volume),complex)
    for i, pos in enumerate(sites):
        for axis, length in enumerate(shape):
            eta = (-1.)**int(sum(pos[:axis]))
            for distance, coef in ((1,math.cos(angle)),(3,-math.sin(angle))):
                end = pos.copy()
                end[axis] += distance
                winding, end[axis] = divmod(end[axis],length)
                j = np.ravel_multi_index(end,shape)
                forward = -1j*eta*(-1.)**winding*coef
                kinetic[i,j] += forward
                kinetic[j,i] += forward.conjugate()
    assert np.max(np.abs(kinetic*(parity[:,None]+parity[None,:]))) < 1e-14
    return sites,parity,kinetic


def hamiltonian(t, par, m, s):
    return s[:,None]*t*s[None,:] + np.diag(m*par*s)


def ed_response(t, par, tspec, m, pattern):
    s = np.sqrt(pattern)
    h = hamiltonian(t,par,m,s)
    targets = np.linalg.eigvalsh(h)
    x = np.sqrt(tspec**2+m*m)
    energy_cost = np.mean(x)-np.mean(np.abs(targets))
    body = m**4*np.mean((pattern-1)**2)
    gradient = m*m*np.sum(np.abs((s[:,None]-s[None,:])*t)**2)/len(s)
    tnorm = max(abs(tspec))
    xnorm = max(x)
    norm_sum_bound = tnorm*max(s)+abs(m)+xnorm*max(s)
    bound = (body+gradient)/(2*xnorm*norm_sum_bound**2)
    assert energy_cost >= bound-2e-13
    return dict(cost_per_site_signed_pair=energy_cost, certified_floor=bound,
                finite_smallest_absolute_eigenvalue=min(abs(targets)))


def cycle(t,par,tspec,m,amplitude,hold):
    volume = len(par)
    s = np.sqrt(1+amplitude*par)
    beta = math.sqrt(1-amplitude**2)
    a = (math.sqrt(1+amplitude)+math.sqrt(1-amplitude))/2
    x = np.sqrt(tspec**2+m*m)
    shifted = np.sqrt((beta*tspec)**2+(m*a)**2)
    excitation = (m*tspec*(a-beta)/(x*shifted))**2*np.sin(hold*shifted)**2
    cyclic = np.mean(2*x*excitation)
    direct = 0.
    excited = 0.
    for signed_mass in (m,-m):
        original = hamiltonian(t,par,signed_mass,np.ones_like(s))
        driven = hamiltonian(t,par,signed_mass,s)
        eo, vo = np.linalg.eigh(original)
        ed, vd = np.linalg.eigh(driven)
        occupied = vo[:,eo<0]
        amplitudes = vd.conj().T @ occupied
        after = vd @ (np.exp(-1j*hold*ed)[:,None]*amplitudes)
        finals = np.abs(vo.conj().T @ after)**2
        direct += (np.sum(eo[:,None]*finals)-sum(eo[eo<0]))/volume
        excited += np.sum(finals[eo>0,:])/volume
    assert abs(cyclic-direct) < 2e-13
    assert abs(float(np.mean(excitation))-excited) < 2e-13
    equilibrium_change = np.mean(x-shifted)
    assert abs(ed_response(t,par,tspec,m,1+amplitude*par)["cost_per_site_signed_pair"]-equilibrium_change)<2e-13
    return dict(checkerboard_quasistatic_work=equilibrium_change,
                sudden_first_switch_work=np.mean(x-(beta*tspec**2+a*m*m)/x),
                cycle_work_formula=cyclic, cycle_work_exact_filled_state=direct,
                surviving_particle_hole_pairs_per_site=excited)


def run():
    material = json.loads((BASE.parent/"../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
    shape = (8,6,4)
    sites,par,t = build(shape,material["angle"])
    tspec = np.linalg.eigvalsh(t)
    assert min(abs(tspec))>0.01
    theta = 2*np.pi*sites[:,0]/shape[0]
    patterns = dict(smooth=1+.2*np.cos(theta),
                    two_harmonics=1+.27*np.cos(theta)+.11*np.sin(2*np.pi*sites[:,1]/shape[1]),
                    checkerboard=1+.55*par)
    y = np.ones(len(sites))
    y[0],y[-1] = .65,1.35
    patterns["one_neutral_transfer"] = y
    assert all(abs(np.mean(p)-1)<1e-13 and min(p)>0 for p in patterns.values())
    rows = []
    for m in [0.,*sorted(material["masses"])]:
        rows.append(dict(mass=m,finite_patterns={name:ed_response(t,par,tspec,m,p) for name,p in patterns.items()},
                         uniform_bulk_curvature=np.mean(m**4/(4*(m*m+tspec**2)**1.5)),
                         checkerboard_cycle=cycle(t,par,tspec,m,.55,1.4)))
    return dict(shape=shape,all_three_antiperiodic=True,space_hilbert=len(sites),
                pump_mean=1.,checkerboard_amplitude=.55,cycle_hold_time=1.4,
                finite_kinetic_absolute_minimum=min(abs(tspec)),finite_kinetic_norm=max(abs(tspec)),
                mass_results=rows)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for p,q in zip(a,b): compare(p,q)
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=3e-12),(a,b)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    file=BASE/"independent_results.json"
    if args.check:
        compare(result,json.loads(file.read_text(encoding="utf-8")))
        print("PASS 3453 independent")
    else:
        file.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
