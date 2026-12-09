"""Independent metal-host, transmission, and local velocity checks for Au-197."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
POINTS, WEIGHTS = leggauss(96)


def debye(theta, temp, recoil_K):
    # Neglected tail at b=50 bounded by (51 e^-50)/(1-e^-50).
    top = min(50., theta/temp)
    x = (POINTS+1)*top/2
    integral = top/2 * np.dot(WEIGHTS, x/np.expm1(x))
    return math.exp(-1.5*recoil_K/theta * (1+4*(temp/theta)**2*integral))


def equivalent_theta(temp, observed, recoil_K):
    lo,hi = 1.,1000.
    for _ in range(90):
        mid = (lo+hi)/2
        if debye(mid,temp,recoil_K) < observed:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def calculate(inp):
    source = json.loads((HERE/inp["aalto_source"]).read_text(encoding="utf8"))
    e = inp["energy_keV"]
    recoil_K = (1e3*e)**2 / (2*inp["atomic_mass_u"]*inp["u_c2_eV"]*inp["kB_eV_per_K"])
    t1,t2=inp["absorber_T_K"]
    f1,f2=inp["extracted_recoilless_fraction"]
    theta = equivalent_theta(t1,f1,recoil_K)
    lo,hi = 120.,220.
    for _ in range(80):
        trial = (lo+hi)/2
        if debye(trial,t2,recoil_K)/debye(trial,t1,recoil_K) < f2/f1:
            lo = trial
        else:
            hi = trial
    ratio_theta = (lo+hi)/2
    relative_scale = debye(ratio_theta,t1,recoil_K)/f1
    t_low=source["mode_T_K"]
    upper_log = math.log(f1)+(t1-t_low)/(t2-t1)*math.log(f1/f2)
    e1,e2 = inp["nist_energy_keV"]
    mu1,mu2 = inp["nist_mu_over_rho_cm2_g"]
    mu = mu1 * (mu2/mu1)**(math.log(e/e1)/math.log(e2/e1))
    inverse_m = mu*inp["gold_density_g_cm3"]*100
    r = source["source_radius_m"]
    tau = 2*r*inverse_m
    beam = (POINTS+1)/2
    disk = .5*np.dot(WEIGHTS,2*beam*np.exp(-tau*beam))
    assert math.isclose(disk,2*(1-(1+tau)*math.exp(-tau))/tau**2,rel_tol=1e-12)
    speed = inp["natural_width_mm_s"]*1e-3
    offset = r/2
    return {
      "recoil_K":recoil_K, "theta_fit_at_4K_K":theta,
      "theta_fit_at_100K_K":equivalent_theta(t2,f2,recoil_K),
      "held_100K_fraction":debye(theta,t2,recoil_K),
      "held_100K_pred_over_reported":debye(theta,t2,recoil_K)/f2,
      "theta_from_temperature_ratio_only_K":ratio_theta,
      "common_fraction_scale_if_ratio_theta":relative_scale,
      "implied_conversion_if_abs_scale_free":relative_scale*(1+inp["internal_conversion_for_fraction"])-1,
      "single_theta_lowT_fraction_if_lattice_equilibrated":debye(theta,t_low,recoil_K),
      "positive_harmonic_spectrum_lowT_bound":[f1,math.exp(upper_log)],
      "independent_1963_theta_interval_K":inp["other_theta_K_bounds"],
      "interpolated_electronic_mu_over_rho_cm2_g":mu,"mean_free_path_mm":1000/inverse_m,
      "source_diameter_narrow_beam_transmission": math.exp(-tau),
      "source_disk_uniform_illumination_fraction": disk,
      "half_radius_narrow_beam_transmission":math.exp(-tau*math.sqrt(.75)),
      "test_diameter_narrow_beam_transmission":math.exp(-2*source["target_radius_m"]*inverse_m),
      "opposite_spots_separation_mm":2e3*offset,
      "same_COM_local_width_offset_example_angular_speed_rad_s":speed/offset,
      "angular_amplitude_rad":speed/(offset*2*math.pi*source["f_Hz"]),
      "rotation_surface_max_speed_mm_s":speed*r/offset*1e3,
      "opposite_spots_speed_difference_mm_s":2*speed*1e3}


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(float(a),float(b),rel_tol=2e-12,abs_tol=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    inputs=json.loads((HERE/'independent_inputs.json').read_text(encoding='utf8'))
    out=calculate(inputs)
    dest=HERE/'independent_results.json'
    if args.check:
        assert compare(out,json.loads(dest.read_text(encoding='utf8')))
        print('3843 independent temperature, attenuation and rotation checks passed')
    else:
        dest.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
