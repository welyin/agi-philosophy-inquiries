"""Seven finite vibrating masses, their common zero-point reaction and one passive clamp."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")
L0 = math.sqrt(8/3)
G = .1
H = .02
D = np.diag(np.full(7,2.)) - np.diag(np.ones(6),1) - np.diag(np.ones(6),-1)
K = D * (G/(2*math.sin(math.pi/16)))**2
spring_modes = np.linalg.eigvalsh(K)
clock = G / L0
omega1 = ((spring_modes[2]-spring_modes[0])/L0**2-clock**2)/(2*clock)
MASS_GAP = math.sqrt(omega1**2-spring_modes[0]/L0**2)
SECTORS = {"vacuum":(0,None), "one_in_mode1":(0,0),
           "photon_and_mode1":(1,0), "one_in_mode3":(0,2)}


def modes(length):
    freq2, vec = np.linalg.eigh(MASS_GAP**2*np.eye(7) + K/length**2)
    omega = np.sqrt(freq2)
    kdiag = np.diag(vec.T @ K @ vec)
    first = -kdiag/(omega*length**3)
    second = 3*kdiag/(omega*length**4) - kdiag**2/(omega**3*length**6)
    return omega, first, second


def vacuum(length):
    return np.array([.5*np.sum(x) for x in modes(length)])


vac0 = vacuum(L0)
BARE_K = 1-vac0[2]
REST = L0 + vac0[1]/BARE_K
assert 0 < BARE_K < 1 and 0 < REST < L0


def total(length, sector, subtract_vacuum=False):
    occ_photon, j = SECTORS[sector]
    omega, first, second = modes(length)
    if subtract_vacuum:
        vals = np.array([.5*(length-L0)**2, length-L0, 1.])
    else:
        elastic = np.array([.5*BARE_K*(length-REST)**2, BARE_K*(length-REST), BARE_K])
        vals = elastic + vacuum(length)
    vals += occ_photon*G*np.array([1/length,-1/length**2,2/length**3])
    if j is not None:
        vals += np.array([omega[j], first[j], second[j]])
    return vals


def equilibrium(sector, subtract_vacuum=False):
    lo,hi = L0-1e-6, math.sqrt(3)
    assert total(lo,sector,subtract_vacuum)[1]<0<total(hi,sector,subtract_vacuum)[1]
    for _ in range(56):
        mid = (lo+hi)/2
        if total(mid,sector,subtract_vacuum)[1]<0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def readout(length):
    w, _, _ = modes(length)
    return {"photon_line":G/length, "mode3_minus_mode1":float(w[2]-w[0]),
            "mode3_plus_mode1":float(w[2]+w[0])}


def compute():
    assert np.max(abs(total(L0,"vacuum")[1:]-[0,1]))<1e-14
    assert abs(total(L0,"photon_and_mode1")[0]-total(L0,"one_in_mode3")[0])<1e-12
    bareloads = {}
    for s in SECTORS:
        length = equilibrium(s)
        alt = equilibrium(s,True)
        energy,force,k = total(length,s)
        assert abs(force)<1e-13 and k>0
        bareloads[s] = {"minimum_length":length,"tangent_stiffness":k,
                        "hold_force_at_initial_L0":total(L0,s)[1],
                        "released_mechanical_work_or_dissipation":total(L0,s)[0]-energy,
                        "line_energies":readout(length),
                        "comparison_exactly_quadratic_vacuum_curve_length":alt}
    probes = []
    for amp in (H/2,H):
        minus = total(L0-amp,"vacuum")[1]
        plus = total(L0+amp,"vacuum")[1]
        probes.append({"amplitude":amp, "minus_plus_hold_forces":[minus,plus],
                       "even_part":(minus+plus)/2,
                       "third_derivative_estimate":(minus+plus)/amp**2})
    diff = .0001
    numerical = (vacuum(L0+diff)[0]-vacuum(L0-diff)[0])/(2*diff)
    assert abs(numerical-vac0[1]) < 5e-9
    for s in SECTORS:
        numerical = (total(L0+diff,s)[0]-total(L0-diff,s)[0])/(2*diff)
        assert abs(numerical-total(L0,s)[1])<5e-9
    return {"gap_parameter":MASS_GAP, "L0":L0, "g":G, "hbar":1.,
            "empty_at_L0_ZP_energy_forceout_stiffness":[vac0[0],-vac0[1],vac0[2]],
            "empty_total_calibration_length_and_stiffness":[L0,1.],
            "passive_linear_spring":{"k":BARE_K,"rest_length":REST},
            "empty_offcenter_response":probes,"sectors":bareloads}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): compare(a,b)
    else:
        assert math.isclose(x,y,abs_tol=2e-12,rel_tol=2e-9)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=compute()
    if args.check:
        compare(data,json.loads(OUT.read_text(encoding="utf-8")))
        print("3433 independent --check passed")
    else:
        OUT.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
