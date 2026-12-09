"""Open diamond, two stationary leads, energy-normalized scattering."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def scatter(energy, detuning, common=0.0):
    h = np.diag([0.,common+detuning,common-detuning,0.])
    for a,b,g in [(0,1,1.),(0,2,1.),(1,3,1.),(2,3,-1.)]:
        h[a,b] = h[b,a] = g
    gamma = math.sqrt(4-energy**2)
    sigma = (energy-1j*gamma)/2
    inv_g = energy*np.eye(4,dtype=complex)-h
    inv_g[0,0] -= sigma
    inv_g[3,3] -= sigma
    g_col = np.linalg.solve(inv_g,[1.,0.,0.,0.])
    reflection = 1-1j*gamma*g_col[0]
    transmission = -1j*gamma*g_col[3]
    dwell = gamma*(abs(g_col[1])**2+abs(g_col[2])**2)
    assert abs(abs(reflection)**2+abs(transmission)**2-1)<2e-12
    return reflection,transmission,float(dwell)


def packet(center, half_width, detuning):
    points, weights = np.polynomial.legendre.leggauss(80)
    received, dwell = 0., 0.
    for x,w in zip(points,weights):
        p = .5*(1+math.cos(math.pi*x))
        _,t,d = scatter(center+half_width*x,detuning)
        received += w*p*abs(t)**2
        dwell += w*p*d
    return {"energy_center":center,"energy_half_width":half_width,"opposite_detuning":detuning,
            "delivered_probability":round(float(received),10),
            "arm_dwell_per_incident_flux":round(float(dwell),10)}


def run():
    for d in (.02,.1,.2,.5,1.):
        _,t,_ = scatter(0.,d)
        assert abs(abs(t)**2-16*d*d/(d*d+4)**2)<1e-12
    center = []
    for energy in (0.,.6,1.35):
        r,t,d = scatter(energy,0.)
        r1 = scatter(energy,0.,common=1e-5)[0]
        r0 = scatter(energy,0.,common=-1e-5)[0]
        derivative = np.angle(r1/r0)/(2e-5)
        assert abs(d+derivative)<2e-9
        assert abs(t)<1e-12 and abs(abs(r)-1)<1e-12
        center.append({"energy":energy,"arm_dwell":round(d,10),
                       "d_reflection_phase_d_common_detuning":round(float(derivative),9)})
    rows=[packet(e,w,d) for e,w in [(0.,.4),(1.35,.2)] for d in (0.,.1,.2)]
    return {"round":3081,"units":"lead and diamond hopping=1; hbar=1","band_center_dark":center,
        "whole_packet_readouts":rows,"fixed_detuning_zero_energy_T":{
            str(d):round(16*d*d/(d*d+4)**2,10) for d in (.05,.1,.2)},
        "physical_device":{"doi":"10.1126/sciadv.adj7195","resonant_frequency_GHz":4.45,
            "published_mean_hopping_over_2pi_MHz_for_zero_pi":[11.75,11.66],
            "two_site_swap_ns_for_zero_pi":[round(250/v,5) for v in [11.75,11.66]],
            "depolarization_time_lower_bound_us":43.0,
            "open_lead_transfer_and_reflection_force_measured_here":False}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checked = parser.parse_args().check
    result = run()
    path = Path(__file__).with_name("independent_results.json")
    if checked:
        if result!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("Saved 3081 results differ")
        print("3081 open diamond transmission and dwell verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
