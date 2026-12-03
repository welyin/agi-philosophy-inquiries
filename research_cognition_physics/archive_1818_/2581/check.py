"""A compact real 3+1 pulse, a finite null screen, and a material sign record."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def h(p):
    if p==0 or p==1:
        return 0.0
    return -p*math.log(p)-(1-p)*math.log1p(-p)


def gauss(function, low, high, knots, weights):
    radius=(high-low)/2
    return radius*sum(w*function((low+high)/2+radius*x) for x,w in zip(knots,weights))


def bessel_profile(x):
    """j_3(x)/x^3 for the dimensionless radius-one ball."""
    if x<1:
        term=1/105
        total=term
        for n in range(1,10):
            term*= -x*x/(2*n*(7+2*n))
            total+=term
        return total
    return ((15/x**4-6/x**2)*math.sin(x)+(1/x-15/x**3)*math.cos(x))/x**3


def fourier_means():
    knots,weights=np.polynomial.legendre.leggauss(14)
    sums=[]
    for power in (1,2,3):
        sums.append(sum(gauss(lambda x: x**power*bessel_profile(x)**2,
                              k*math.pi,(k+1)*math.pi,knots,weights) for k in range(180)))
    return sums[0]/sums[1],sums[2]/sums[1]


def calculate():
    config=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    radius=config["sphere_radius"]
    centre=config["centre_in_radii"]*radius
    sigma_pi2=77/(16*math.pi*radius)
    sigma_phi2=77*radius/(120*math.pi)
    inv_k,k_mean=fourier_means()
    assert abs(k_mean/2-radius*sigma_pi2)<1e-7
    assert abs(inv_k/2-sigma_phi2/radius)<1e-8
    amplitude=math.sqrt(sigma_pi2)*config["readout_snr"]
    energy=amplitude**2/2
    boost=2*math.pi*centre*energy
    norm=1/math.sqrt(4*math.pi*radius**3*(1/3-4/5+6/7-4/9+1/11))
    constant=amplitude*norm*radius**2/12
    start=(centre-radius)/2
    boundary=(centre+radius)/2

    def null_window(stop,order,full=False):
        knots,weights=np.polynomial.legendre.leggauss(order)
        def time_integrand(t):
            # w=r-t is stable also on the far tail of the null cone.
            wlo=max(abs(t-centre)-t,-radius)
            if wlo>=radius:
                return 0.0
            def radial_integrand(w):
                r=t+w
                z=1-(w/radius)**2
                derivative=constant*(6*w*z*z*(centre+w)/radius**2-z**3*(t-centre)/r)/r**2
                return r*derivative**2
            return 4*math.pi**2*t*gauss(radial_integrand,wlo,radius,knots,weights)
        early=gauss(time_integrand,start,min(stop,boundary),knots,weights)
        if full:
            return early+gauss(lambda v: time_integrand(1/v)/v**2,0,1/boundary,knots,weights)
        return early+gauss(time_integrand,boundary,stop,knots,weights) if stop>boundary else early

    assert abs(null_window(boundary,96,True)-boost)<1e-9
    windows=[]
    for multiple in config["horizon_clock_end_in_radii"]:
        t=multiple*radius
        value=null_window(t,64)
        assert abs(null_window(t,96)-value)<1e-9
        outer=math.sqrt(max(0,(t+radius)**2-(t-centre)**2))
        windows.append({"cutoff":t,"max_transverse_radius":round(outer,9),
                        "boost_energy_flux":round(value,9),"fraction_of_full":round(value/boost,9)})
    assert windows[0]["max_transverse_radius"]<config["angular_aperture_first_in_radii"]*radius
    snr=amplitude/math.sqrt(sigma_pi2)
    p=math.erfc(snr/math.sqrt(2))/2
    s=math.exp(-2*amplitude**2*sigma_phi2)
    flip=config["early_tag_flip_probability"]
    return {"initial_inertial_energy":round(energy,10),"centre_detector_temperature":round(1/(2*math.pi*centre),10),
            "pi_f_vacuum_variance":round(sigma_pi2,10),"phi_f_vacuum_variance":round(sigma_phi2,10),
            "sign_error_probability":round(p,10),"global_coherent_overlap":round(s,10),
            "wedge_Holevo_lower_sign_bit":round(math.log(2)-h(p),10),
            "wedge_Holevo_upper_pure_global_ensemble":round(h((1-s)/2),10),
            "conditional_family_relative_entropy":round(boost,10),"finite_horizon_windows":windows,
            "Gaussian_data_processing_lower_on_boost":round(snr**2/2,10),
            "early_noisy_flag_recoverable_fraction_displacement_work":round((1-2*flip)**2,10),
            "full_boost_after_optimal_early_feedback":round(boost*(1-(1-2*flip)**2),10),
            "model_predictions_not_observations":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    txt=json.dumps(calculate(),ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    target=HERE/"results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=txt:
            raise SystemExit("stored results differ")
    else:
        target.write_text(txt,encoding="utf-8")
    print("2581",hashlib.sha256(txt.encode("utf-8")).hexdigest()[:12])
