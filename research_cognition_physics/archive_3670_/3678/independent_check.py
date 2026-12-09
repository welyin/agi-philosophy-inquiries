"""Number-relaxation clock using only the mean triplet cross section on a finite window."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clock_primitive(z):
    return math.log(z/(1-z)) - 1/z - 0.5/z**2


def solve():
    old = read(HERE.parent/"3677/results.json")
    m = read(HERE.parent/"3674/inputs.json")["reference_electron_mass_MeV"]
    const = read(HERE.parent/"3676/inputs.json")
    alpha = const["fine_structure"]
    planck = const["planck_mass_unreduced_MeV"]
    hbar = const["hbar_MeV_s"]
    endpoint = old["endpoint"]
    assert endpoint["binary_only"]["z"] > 0.3018
    Tlo, Thi, zlo = 1.41, 1.89, 0.3018
    assert Tlo < endpoint["with_number_changing"]["T_MeV"] < endpoint["binary_only"]["T_MeV"] < Thi
    H = math.sqrt(8*math.pi*(old["initial_u_MeV4"]+old["spectator_neutrino_u_MeV4"])/3)/planck
    kl, kh, pl, ph, wl, wh = 1.5, 2., .5, 1., 2.55, 2.70
    El, Eh = math.hypot(m,pl), math.hypot(m,ph)
    angle_min_w_ceiling = kh*(El-pl)/m
    angle_max_w_floor = kl*(El+pl)/m
    assert angle_min_w_ceiling < wl < wh < angle_max_w_floor
    a, b = wl/m, wh/m
    assert 4.6 < a < b < 6
    coefficients = (0.582814, -0.29842, 0.04354, -0.0012977)
    ordinary_mean = alpha**3/m**2 * sum(c*(b**(j+1)-a**(j+1))/(j+1)
                     for j,c in enumerate(coefficients))/(b-a)
    fit_w_integral = alpha**3 * sum(c*(b**(j+2)-a**(j+2))/(j+2)
                     for j,c in enumerate(coefficients))
    sigma_mean_lower = fit_w_integral/(wh*(wh-wl))/2
    # Weighted-contract lower implies this ordinary mean bound for any nonnegative shape.
    kernel = (m**2/(2*math.pi**4) * Tlo**2 *
              (math.exp(-kl/Tlo)-math.exp(-kh/Tlo)) *
              (math.exp(-El/Tlo)-math.exp(-Eh/Tlo)) /
              (1+math.exp(-m/Thi))**4)
    kw = kernel * fit_w_integral/2
    ko = kernel * wl * (wh-wl)
    massless_susceptibility = (7/3)*Thi**3
    per_mev2_microbarn = 197.3269804**2*1e4
    clocks = []
    for z1 in [0.90,0.99,0.999,0.9999]:
        delta = clock_primitive(z1)-clock_primitive(zlo)
        seconds = hbar*massless_susceptibility*delta/kw
        min_mean = massless_susceptibility*delta*H/(.01*ko)
        clocks.append(dict(target_z=z1,seconds_upper=seconds,H_time_upper=seconds*H/hbar,
                           sufficient_arithmetic_mean_microbarn=min_mean*per_mev2_microbarn))
    z1 = .9999
    hi = 1.4144
    lo = 1.4141
    def density_box(T,z):
        cap = 80.
        p = np.linspace(0,cap,524289)
        bins = np.diff(p**3)/3
        low = high = 0.
        for g, mass, sign in [(2,0,-1),(8,m,1),(8,2*m,1),(8,3.2*m,1)]:
            E = np.hypot(mass,p)
            # Skip the removable singularity of the massless energy integrand.
            if mass==0 and z==1:
                ef=np.ones_like(p)*T
                ef[1:]=p[1:]/np.expm1(p[1:]/T)
                low+=g*np.sum(bins*ef[1:])
                high+=g*np.sum(bins*ef[:-1])
            else:
                f=1/(np.exp(E/T)/z+sign)
                low+=g*np.sum(bins*E[:-1]*f[1:])
                high+=g*np.sum(bins*E[1:]*f[:-1])
        def tail(power):
            return math.exp(-cap/T)*T**(power+1)*math.factorial(power)*sum(
                (cap/T)**i/math.factorial(i) for i in range(power+1))
        high+=26*(tail(3)+3.2*m*tail(2))/(1-math.exp(-cap/T))
        return [low/(2*math.pi**2),high/(2*math.pi**2)]
    energy_lo,energy_hi=density_box(lo,1),density_box(hi,z1)
    assert energy_hi[0]>old["initial_u_MeV4"]>energy_lo[1]
    def photon_band(T,z,k0,k1):
        x = np.linspace(k0,k1,32769)
        bins=np.diff(x**3)/3
        f=1/(np.exp(x/T)/z-1)
        return [np.sum(bins*f[1:]),np.sum(bins*f[:-1])]
    old_ratio = endpoint["with_number_changing"]["count_ratio"]
    lower = photon_band(lo,z1,.25,.50)[0]/photon_band(hi,1,3.,3.25)[1]
    upper = photon_band(hi,1,.25,.50)[1]/photon_band(lo,z1,3.,3.25)[0]
    assert .99*old_ratio < lower < old_ratio < upper < 1.01*old_ratio
    return dict(H_per_s=H/hbar,angle_max_of_min_w=angle_min_w_ceiling,
                angle_min_of_max_w=angle_max_w_floor,
                haug_fit_arithmetic_mean_microbarn=ordinary_mean*per_mev2_microbarn,
                weighted_contract_implies_arithmetic_mean_microbarn=sigma_mean_lower*per_mev2_microbarn,
                rate_coefficient_MeV4=kw, clocks=clocks,
                late_temperature_box_MeV=[lo,hi],
                late_energy_density_bracket_MeV4=[energy_lo[1],energy_hi[0]],
                late_band_ratio_box=[lower,upper],
                conservative_fractional_spectrum_error=max(1-lower/old_ratio,upper/old_ratio-1))


def verify(new, old):
    if isinstance(new,dict):
        return new.keys()==old.keys() and all(verify(v,old[k]) for k,v in new.items())
    if isinstance(new,list):
        return len(new)==len(old) and all(verify(x,y) for x,y in zip(new,old))
    return math.isclose(new,old,rel_tol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=solve()
    if args.check:
        assert verify(result,read(HERE/"independent_results.json"))
        print("3678 independent finite-window and susceptibility-clock bounds passed")
    else:
        print(json.dumps(result,indent=2))
