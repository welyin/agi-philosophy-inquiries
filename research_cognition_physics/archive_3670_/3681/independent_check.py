"""Independent incoming-neutrino phase-space and detailed-balance check."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def fermi(energy, temperature):
    rem = np.exp(-energy / temperature)
    return rem / (1 + rem)


def calibration(s, mass):
    b = np.sqrt(np.maximum(0., 1 - 4 * mass**2 / s))
    return b * (3 - b*b) / 2


def invariant_spin_check(energy, mass, coupling):
    s = energy**2
    b = math.sqrt(1-4*mass**2/s)
    direction, weight = np.polynomial.legendre.leggauss(8)
    ac_bd = s**2*(1-b*direction)**2/16
    ad_bc = s**2*(1+b*direction)**2/16
    squared = 16*coupling**2*(ac_bd + ad_bc + mass**2*s/2)
    return float(2*math.pi*b/(64*math.pi**2*s) * (weight @ squared))


def endpoints(rows, target):
    solutions = []
    for i in range(3):
        keep = np.arange(3) != i
        candidate = np.zeros(3)
        candidate[keep] = np.linalg.solve(rows[:, keep], target)
        if np.all(candidate >= 0):
            solutions.append(candidate)
    return np.array(sorted(solutions, key=lambda x: -x[0]))


def integrate(mass, gate, hot, cold, normalization, flavours, cutoff, order):
    flo, fhi = (2*mass, cutoff) if gate is None else (max(gate[0],2*mass),gate[1])
    if flo >= fhi:
        return 0.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    unit, unit_weight = (1+nodes)/2, weights/2
    # Axial symmetry of the Fermi baths. Three azimuths integrate the vector
    # spin trace exactly because it has harmonics only through order two.
    cos_phi = np.cos(2*math.pi*np.arange(3)/3)
    charged_cos = nodes[None,None,:]
    charged_sin = np.sqrt(1-charged_cos**2)
    total = 0.
    boundaries = sorted({flo,cutoff,*[x for x in (fhi,3.,6.,12.) if flo<x<cutoff]})
    for low, high in zip(boundaries,boundaries[1:]):
        energies = low + (high-low)*unit**2
        energy_weights = unit_weight * (high-low)*2*unit
        for energy, ew in zip(energies,energy_weights):
            # y is the absolute energy asymmetry of the massless incoming pair.
            ymax = math.sqrt(max(0.,1-(flo/energy)**2))
            ysplit = math.sqrt(max(0.,1-(fhi/energy)**2))
            for left, right in ((0.,ysplit),(ysplit,ymax)):
                if right <= left:
                    continue
                y = right - (right-left)*unit**2
                yw = unit_weight*(right-left)*2*unit
                shi = np.minimum(fhi**2, energy**2*(1-y**2))
                width = np.maximum(0.,shi-flo**2)[:,None]
                s = flo**2 + width*unit**2
                sw = width*2*unit*unit_weight
                q = np.sqrt(np.maximum(0.,energy**2-s))
                b = np.sqrt(np.maximum(0.,1-4*mass**2/s))
                nu_cos = np.divide(energy*y[:,None],q,out=np.zeros_like(q),where=q>0)
                nu_cos = np.clip(nu_cos,-1,1)[:,:,None]
                nu_sin = np.sqrt(1-nu_cos**2)
                cm_angle_squared = sum((nu_cos*charged_cos+nu_sin*charged_sin*v)**2
                                       for v in cos_phi)/len(cos_phi)
                b2 = b[:,:,None]**2
                differential = (2-b2+b2*cm_angle_squared)/(2*(1-b2/3))
                charged_offset = (q*b)[:,:,None]*charged_cos
                fplus = fermi((energy+charged_offset)/2,hot)
                fminus = fermi((energy-charged_offset)/2,hot)
                nu1 = fermi(energy*(1+y)/2,cold)[:,None,None]
                nu2 = fermi(energy*(1-y)/2,cold)[:,None,None]
                gain = fplus*fminus*(1-nu1)*(1-nu2)
                loss = nu1*nu2*(1-fplus)*(1-fminus)
                blocked = (differential*(gain-loss)) @ unit_weight
                total += ew*energy**2 * (yw @ np.sum(sw*s**2*calibration(s,mass)*blocked,axis=1))
    return float(total*flavours*normalization/(32*math.pi**4))


def calculate():
    cfg = read("inputs.json")
    old = read(cfg["matter"])
    masses = np.array(old["relative_masses"])*old["reference_electron_mass_MeV"]
    copies = np.full(3,old["dirac_copies_per_mass"])
    extras = np.array(cfg["extra_copies_by_mass"])
    assert np.array_equal(copies-extras,[1,0,0])
    cal = calibration(cfg["calibration_cm_energy_MeV"]**2,masses)
    rows = np.array([np.ones(3),cal])
    target = rows @ np.ones(3)
    assert target[0] == cfg["sum_of_extra_vector_weights"]
    extrema = endpoints(rows,target)
    assert len(extrema)==2 and np.allclose(extrema @ rows.T,target,atol=1e-13)
    band = cfg["held_out_cm_energy_band_MeV"]
    triad = np.vstack((rows,calibration(np.mean(band)**2,masses)))
    singular_values = np.linalg.svd(triad,compute_uv=False)
    assert singular_values[-1]>.05 and (2*masses[0]<band[0]<band[1]<2*masses[1])
    # Per-copy coupling squares, realizable for 1+2+2 extra species.
    assert np.allclose((extrema/extras) @ extras,extrema.sum(axis=1))
    cold, hot = cfg["neutrino_temperature_MeV"],cfg["charged_temperature_MeV"]
    norm = cfg["contact_G_MeV_inverse_squared"]**2/(6*math.pi)
    spin_rates = np.array([invariant_spin_check(4.,m,cfg["contact_G_MeV_inverse_squared"]) for m in masses])
    assert np.allclose(spin_rates,16*norm*cal,rtol=2e-14,atol=0.)
    def run(gate, n, cut):
        return np.array([integrate(m,gate,hot,cold,norm,cfg["neutrino_flavours"],cut,n) for m in masses])
    full = run(None,32,20.)
    gate = run(band,32,20.)
    full0 = run(None,20,16.)
    gate0 = run(band,20,16.)
    assert np.allclose(full,full0,atol=1e-38,rtol=1e-6)
    assert np.allclose(gate,gate0,atol=1e-38,rtol=1e-6)
    equal = integrate(masses[0],band,hot,hot,norm,cfg["neutrino_flavours"],12.,12)
    assert abs(equal)<1e-41
    z = 20/hot
    moment = hot**9*math.factorial(8)*math.exp(-z)*sum(z**k/math.factorial(k) for k in range(9))
    tail = cfg["neutrino_flavours"]*norm*moment/(96*math.pi**4)
    return dict(incoming_neutrino_measure="dE dy ds; explicit gain minus loss, three CM azimuths",
                calibration=target.tolist(),feasible_vertices=extrema.tolist(),
                rank_singular_values=singular_values.tolist(),finite_window_status="only extra light copy is open",
                common_ordinary_electron_copies=(copies-extras).tolist(),
                four_MeV_spin_trace_unit_cross_sections=spin_rates.tolist(),
                tail_above_20_MeV_per_weight_bound=tail,
                event_heat_unit_full=full.tolist(),event_heat_unit_gate=gate.tolist(),
                event_heat_full=(extrema@full).tolist(),event_heat_gate=(extrema@gate).tolist(),
                relative_grid_change_full=float(max(abs(full0/full-1))),
                relative_grid_change_gate=abs(float(gate0[0]/gate[0]-1)),
                equal_temperature_null=equal)


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(abs(a[k]-b[k])<1e-12 if k.startswith("relative_grid_change")
                                          else matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-40)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true",help="verify the saved independent results (default)")
    args=parser.parse_args()
    result=calculate()
    if args.write:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    else:
        assert matches(result,read("independent_results.json"))
        print("3681 independent initial-neutrino integration, rank and gate verified")
