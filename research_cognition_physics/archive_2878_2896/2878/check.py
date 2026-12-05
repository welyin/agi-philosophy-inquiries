"""Check unequal-time propagation in the same regularized Higgs oscillator lattice."""
import argparse
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads((HERE / p).read_text(encoding="utf8"))


def taylor_kernel(shape, distance, max_frequency, width, centre):
    """Integrate the cosine Taylor polynomial using exact toroidal stencil powers."""
    width = Fraction(str(width))
    centre = Fraction(str(centre))
    power = {(0,0,0): 1}
    approx = Fraction(0)
    for n in range(11):
        k = 2*n
        moment = ((centre+width)**(k+2)+(centre-width)**(k+2)-2*centre**(k+2))
        moment /= width**2*(k+1)*(k+2)
        approx += (-1)**n*power.get((distance,0,0),0)*moment/math.factorial(k)
        new = defaultdict(int)
        for site, count in power.items():
            new[site] += 97*count
            for axis, side in enumerate(shape):
                for step in (-1,1):
                    dest = list(site)
                    dest[axis] = (dest[axis]+step)%side
                    new[tuple(dest)] -= 16*count
        power = new
    # Cosine, Taylor to degree 21 (the last odd coefficient vanishes).
    remainder = (max_frequency*float(centre+width))**22/math.factorial(22)
    return float(approx), remainder


def run():
    cfg = read("inputs.json")
    box = read(cfg["box"])["narrow"]
    a = read(cfg["grid"])["initial_spacing_times_mass"]
    assert a == .25
    shape = box["grid"]
    distance = cfg["separation_sites"]
    ix, iy, iz = np.ogrid[:shape[0], :shape[1], :shape[2]]
    d = 1+sum((2/a*np.sin(np.pi*j/n))**2 for j,n in zip((ix,iy,iz),shape))
    omega = np.sqrt(d)
    width = cfg["pulse_width"]
    start = cfg["receive_start"]
    lam, step = cfg["ramsey_lambda"],cfg["displacement"]
    weight = np.sinc(omega*width/(2*np.pi))**2
    k = float(np.mean(np.cos(omega*start)*np.cos(2*np.pi*distance*ix/shape[0])*weight))
    s = float(np.mean(weight/(2*omega)))
    wmax = math.sqrt(1+12/a**2)
    poly, rem = taylor_kernel(shape,distance,wmax,width,start)
    assert abs(k-poly) < rem+2e-15
    ideal_gap = math.exp(-lam**2*s/2)*abs(math.sin(lam*step*k))
    flat_lower = math.exp(-lam**2/4)*math.sin(lam*step*(poly-rem))
    clock = read(cfg["work_clock"])
    total = clock["pointer_time_tau"]+clock["recouple_time_tau"]+start+width
    h = cfg["hubble_bound"]
    kap = read(cfg["gravity"])["dimensionless_einstein_coupling"]
    rho0 = read(cfg["loaded_model"])["initial_density"]+2*cfg["additional_bank_per_active_site"]/box["volume"]
    hubble = math.sqrt(kap*rho0/3)+(3*kap*rho0*math.exp(6*h*total)+3*h*h)*total
    assert hubble < h
    # In scaled phase-space coordinates the old vacuum evolves by rotations.
    err = math.expm1(total*wmax*math.expm1(5*h*total))
    k_err = wmax*err
    s_err = wmax/2*(2*err+err**2)
    err_gap = lam*step*k_err+lam**2*s_err/2
    assert (distance-1)*a*math.exp(-h*total) > start+width
    strict_eps = (flat_lower-err_gap)/2
    k_cut = cfg["low_band_k_in_mass_units"]
    return {"finite_pulse_kernel":k,"exact_stencil_polynomial":poly,"kernel_remainder":rem,
            "pointer_variance":s,"plus_minus_probability_gap_flat":ideal_gap,
            "analytic_gap_uniform_vacuum_bound":flat_lower,"metric_error_on_gap":err_gap,
            "conditional_probability_gap_lower_using_spectral_sum":ideal_gap-err_gap-2e-13,
            "strict_causal_uniform_error_floor_using_analytic_bound":strict_eps,
            "gap_after_two_readout_allowances_and_analytic_bound":2*(strict_eps-cfg["local_readout_bias"]),
            "source_mean_field_work":float(step**2*np.mean(d*weight)/2),
            "read_mean_field_work":float(lam**2*np.mean(weight)/8),
            "peak_source_negative_square_completion":math.exp(3*h*total)*step**2/(2*width**2),
            "hubble_bootstrap":hubble,"continuum_band_phase_error_at_end":(start+width)*a*a*k_cut**4/24}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys() == b.keys()
        for key in a: compare(a[key],b[key])
    else:
        assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-20)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=run()
    if args.check: compare(values,read("results.json"))
    else: (HERE/"results.json").write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    print("2878 two spacelike ports, exact stencil and source PASS")

