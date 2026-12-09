"""Sum the four quantum paths at each initial mechanical and uniform-field momentum."""
import argparse
import json
from math import pi
from pathlib import Path
from runpy import run_path

import numpy as np
from numpy.polynomial.hermite import hermgauss

HERE = Path(__file__).resolve().parent
OLD = run_path(str(HERE.parent/"../archive_3246_3280/3280"/"independent_check.py"))


def calculate():
    cfg = json.loads((HERE/"independent_inputs.json").read_bytes())
    n,u,k,q = (cfg[name] for name in ("L","U","K","q"))
    p,t,s = (cfg[name] for name in ("first_right_probability","wait","delay"))
    kick = cfg["kappa"]
    m1,m2 = cfg["support_masses"]
    mu = m1*m2/(m1+m2)
    probe = tuple(cfg["xy_probe"])
    rho = np.zeros((n,)*3)
    rho[0,0,0],rho[-cfg["r"],0,0] = q,-q
    link = np.zeros((3,)+(n,)*3)
    link[0,0,0,0] = q
    old = OLD["gauss_field"](rho)
    new = OLD["gauss_field"](rho+OLD["divergence"](link))
    dv = u/2*np.sum(new**2-old**2)
    momenta,d,all_freq,pxx,keep = OLD["oscillator_modes"](n,u,k)
    freq = all_freq[keep]
    number = q*q*u/(2*n**3)*pxx[keep]/freq
    energy = number*freq
    rot = np.exp(-1j*t*freq)
    field_overlap = np.exp(number @ (rot-1))
    # For a Hermitian linear observable B, <late|B|early>/<late|early>
    # is its annihilation part evaluated on early and its creation part on late.
    projection = (-d[1]*np.exp(1j*sum(x*y for x,y in zip(momenta,probe))))[keep]
    def annihilation(age):
        return 1j*q*u/(2*n**3)*np.sum(projection*np.exp(-1j*age*freq)/freq)
    early,late = annihilation(t+s),annihilation(s)
    b_early,b_late = 2*early.real,2*late.real
    for age,expected in ((t+s,b_early),(s,b_late)):
        e,b = OLD["impulse"](link,u,k,age,72)
        np.testing.assert_allclose(b[(2,)+probe],expected,atol=6e-12)
    weak = early+late.conjugate()
    b_roundtrip = b_early-b_late
    nodes,w = hermgauss(cfg["wavepacket_hermite_nodes"])
    weight = np.outer(w,w)/pi
    momentum = np.sqrt(2)*nodes[:,None]*cfg["relative_momentum_sigma"]
    uniform = np.sqrt(2)*nodes[None,:]*cfg["electric_zero_mode_sigma"]
    kin = ((momentum+kick)**2-momentum**2)/(2*mu)
    dq = q/n**1.5
    stat = dv+u/2*((uniform+dq)**2-uniform**2)
    gap = kin+stat
    overlap = field_overlap*np.exp(-1j*t*gap)
    first_work = p*np.sum(weight*(gap+energy.sum()))
    first_mech = p*np.sum(weight*kin)
    by_phase = {}
    a = 2*p*(1-p)
    for phi in cfg["phase_in_pi"]:
        cross = np.exp(-1j*pi*phi)*overlap
        right = a*(1+cross.real)
        left = (1-p)**2+p**2-a*cross.real
        np.testing.assert_allclose(right+left,1)
        pf = np.sum(weight*right)
        initial_p_given_right = np.sum(weight*momentum*right)/pf
        final_mech = np.sum(weight*right*kin)
        # In the left sector the no-hop branch is vacuum, hence its
        # cross matrix element of normal-ordered oscillator energy is zero.
        final_energy = (a*(gap+sum(energy)) +
                        p**2*sum(energy*abs(rot-1)**2) +
                        a*np.real(cross*(gap+energy@rot)))
        n_b = p*(1-p)*np.sum(weight*(b_early+b_late+2*np.real(cross*weak)))
        left_b = p**2*b_roundtrip-a*np.sum(weight*np.real(cross*(weak-b_late)))
        mean_b = n_b+left_b
        np.testing.assert_allclose(mean_b,p*b_early+(pf-p)*b_late,atol=2e-13)
        by_phase[str(phi)] = {
            "right":float(pf),"second_support_impulse":float(kick*(pf-p)),
            "mean_initial_relative_p_given_final_right":float(initial_p_given_right),
            "mean_final_relative_p_given_final_right":float(initial_p_given_right+kick),
            "second_mechanical_work":float(final_mech-first_mech),
            "second_control_work":float(np.sum(weight*final_energy)-first_work),
            "B":float(mean_b),"nB":float(n_b),"connected_nB":float(n_b-pf*mean_b),
            "B_given_right":float(n_b/pf),"B_given_left":float(left_b/(1-pf))}
    return {"before_second":{"energy_injected":float(first_work),"into_supports":float(first_mech)},
            "after_second_by_phase_pi":by_phase}


def compare(got,saved):
    if isinstance(got,dict):
        assert got.keys()==saved.keys()
        for name in got:
            compare(got[name],saved[name])
    else:
        np.testing.assert_allclose(got,saved,atol=4e-12,rtol=2e-10)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    checking = parser.parse_args().check
    data = calculate()
    out = HERE/"independent_results.json"
    if checking:
        compare(data,json.loads(out.read_bytes()))
        print("3285 independent: branch-resolved magnetic flux, two-support momentum and control work verified")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
