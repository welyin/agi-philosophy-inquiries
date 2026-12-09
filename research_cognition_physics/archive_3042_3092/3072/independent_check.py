"""Retarded finite-ball longitudinal response and a real thermoacoustic comparison."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def sphere_form(x):
    if abs(x)<1.e-4:
        return 1 - x*x/10 + x**4/280
    return 3*(math.sin(x)-x*math.cos(x))/x**3


def ball_average(dist,a,k,nodes,weights):
    pos=a*(nodes+1)/2
    radial=1.5*weights*(pos/a)**2
    sep=np.sqrt(np.asarray(dist)[...,None,None]**2+pos[:,None]**2
                -2*np.asarray(dist)[...,None,None]*pos[:,None]*nodes[None,:])
    return np.sum(np.exp(1j*k*sep)/sep*radial[:,None]*weights[None,:]/2,axis=(-2,-1))


def average_twice(r,a,b,k):
    nodes,weights=np.polynomial.legendre.leggauss(14)
    v=b*(nodes+1)/2
    radial=1.5*weights*(v/b)**2
    distance=np.sqrt(r*r+v[:,None]**2-2*r*v[:,None]*nodes[None,:])
    return np.sum(ball_average(distance,a,k,nodes,weights)*radial[:,None]*weights[None,:]/2)


def run():
    c=1507.
    a,b=.1e-3,.15e-3
    radii=[.01,.02,.03]
    freqs=[250000.,500000.]
    records={}
    for r in radii:
        amps=[]
        for f in freqs:
            k=2*math.pi*f/c
            calculated=cmath.exp(1j*k*r)*sphere_form(k*a)*sphere_form(k*b)/r
            computed=average_twice(r,a,b,k)
            assert abs(computed-calculated)/abs(calculated)<1e-12
            amps.append(abs(computed))
        records[str(r)]={"second_over_first_scalar":round(amps[1]/amps[0],10),
            "second_over_first_two_strain_vertices":round(4*amps[1]/amps[0],10),
            "complete_window_us":[1e6*(r-a-b)/c,4+1e6*(r+a+b)/c]}
    # Integrate a compact sin^4 source and its analytic second derivative.
    T=4e-6
    nodes,weights=np.polynomial.legendre.leggauss(24)
    phase=math.pi*(1+nodes)/2
    f=np.sin(phase)**4
    fpp=(math.pi/T)**2*(12*np.sin(phase)**2*np.cos(phase)**2-4*np.sin(phase)**4)
    assert abs(T/2*np.dot(weights,f) - 3*T/8)<1e-18
    assert abs(T**2/2*np.dot(weights,fpp))<1.e-12
    d1,d2,corrected,mc=4.239,4.255,4.147,4.060
    return {"round":3072,"c_m_s":c,"source_radius_m":a,"receiver_radius_m":b,
        "design_freq_hz":freqs,"three_design_receivers":records,
        "pulse_duration_us":4,"normalized_scalar_phase_area_us":1.5,
        "normalized_strain_full_window_phase":0,"radius_factor_r3_over_r1_at_same_frequency":1/3,
        "experimental_comparison":{"url":"https://doi.org/10.1118/1.4905047",
        "reported_axial_range_mm_3p5_and_10_MHz":[d1,d2],"reported_range_scatter_mm":.030,
        "range_equivalent_delay_us":[d1*1000/c,d2*1000/c],
        "between_transducer_difference_ns":(d2-d1)*1e6/c,
        "published_source_profile_model_distance_mm":mc,"published_corrected_distance_mm":corrected,
        "residual_after_correction_um":round((corrected-mc)*1000),
        "bipolar_peak_time_ns_point_and_finite_detector_simulations":[90,110],
        "bipolar_peak_time_ns_measured":[132,25]},
        "clock_phase_test_performed_on_actual_experiment":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    result=run()
    path=HERE/"independent_results.json"
    if verify:
        if result!=json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("Saved 3072 results differ")
        print("3072 finite-window acoustic transfer verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
