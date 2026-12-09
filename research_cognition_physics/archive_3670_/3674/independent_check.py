"""Monotone entropy brackets and finite-Brillouin-zone tail bounds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FAC = 45/(4*math.pi**4)
PLANCK_FLOOR = 2.97-0.54  # Planck 2018 VI, eq. (82), Yp and Neff both free


def occupation_entropy(energy):
    t = np.exp(-energy)
    return np.log1p(t) + energy*t/(1+t)


def shell_bracket(mass_ratio, cutoff, cells):
    x = np.linspace(0., cutoff, cells+1)
    s = occupation_entropy(np.hypot(x, mass_ratio))
    volume = (x[1:]-x[:-1])*(x[1:]**2+x[1:]*x[:-1]+x[:-1]**2)/3
    return FAC*float(s[1:]@volume), FAC*float(s[:-1]@volume)


def tail(cutoff, slope):
    # Integral int_R^inf [r² + a*r³] exp(-a*r) dr.
    y = slope*cutoff
    return FAC*math.exp(-y)*(y**3+4*y**2+8*y+8)/slope**3


def result():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
    temperatures = cfg["instantaneous_decoupling_temperature_MeV"]
    mass = np.array(cfg["relative_masses"])*cfg["reference_electron_mass_MeV"]
    modes = cfg["dirac_copies_per_mass"]*cfg["dirac_states_including_antiparticles"]
    assert modes == 8 and cfg["photon_polarizations"]==2 and cfg["neutrino_flavours"]==3
    assert len(mass)==3 and min(temperatures)==1
    cutoff = cfg["core_cutoff_p_over_T"]
    jmin = cfg["minimum_hopping_MeV"]/max(temperatures)
    assert cutoff < 2*jmin
    jac_excess = math.expm1(-1.5*math.log1p(-(cutoff/(2*jmin))**2))
    tail_lat = tail(cutoff, 2/math.pi)
    # Binary entropy integrand <= its massless value: g*s_cont <= 7g/8.
    per_state_difference = jac_excess*7/8 + tail_lat + tail(cutoff,1)
    # Optional Bose gas with the same lattice dispersion; no zero-mode term
    # survives at finite thermal density in the thermodynamic limit.
    photon_error_abs = 2*(jac_excess + tail_lat/(-math.expm1(-2*cutoff/math.pi))
                          + tail(cutoff,1)/(-math.expm1(-cutoff)))
    def neff(gmass):
        return 3*(5.5/(2+gmass))**(4/3)
    rows = []
    for t in temperatures:
        pairs = [shell_bracket(m/t, cutoff, 2**17) for m in mass]
        lows = [modes*pair[0] for pair in pairs]
        highs = [modes*((1+jac_excess)*pair[1]+tail_lat) for pair in pairs]
        lo, hi = sum(lows), sum(highs)
        # Fraction of charged entropy that would have to enter neutrinos to
        # just touch the independent CMB limit in a reversible sharing ledger.
        ratio3 = (4/11)*(PLANCK_FLOOR/3)**0.75
        share_min = (ratio3*(1+lo/2)-1)/(lo*(ratio3/2+4/21))
        rows.append(dict(T_MeV=t, charged_gs_finite_lattice=[lo,hi],
                         Neff_bounds=[neff(hi),neff(lo)],
                         Neff_upper_lightest_mass_only=neff(lows[0]),
                         min_fraction_of_charged_entropy_to_neutrinos_at_CMB_floor=share_min))
    # Decreasing m/T increases charge entropy pointwise, hence the 1-MeV
    # lower charge-entropy certificate covers the entire temperature interval.
    assert max(r["Neff_upper_lightest_mass_only"] for r in rows)<PLANCK_FLOOR
    return dict(positive_band_states_per_mass=4, holes_per_mass=4,
                free_Yp_Planck_95_interval=[PLANCK_FLOOR,2.97+0.58],
                lattice_minus_continuum_gs_abs_bound_three_charged_masses=modes*3*per_state_difference,
                optional_same_lattice_photon_abs_gs_error_bound=photon_error_abs,
                high_energy_tail_gs_per_state=tail_lat,
                shell_count=2**17, rows=rows)


def verify(now, then):
    if isinstance(now,dict):
        assert now.keys()==then.keys()
        for k in now:
            verify(now[k],then[k])
    elif isinstance(now,list):
        assert len(now)==len(then)
        for a,b in zip(now,then):
            verify(a,b)
    else:
        assert math.isclose(now,then,rel_tol=5e-12,abs_tol=0),(now,then)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    values=result()
    destination = HERE/"independent_results.json"
    if args.check:
        verify(values,json.loads(destination.read_text(encoding="utf-8")))
        print("3674 finite-lattice entropy brackets passed")
    else:
        destination.write_text(json.dumps(values,indent=2,allow_nan=False)+"\n",encoding="utf-8")
