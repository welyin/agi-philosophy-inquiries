"""Finite closed-box energy transfer and weak static exterior acceleration."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


P = read("inputs.json")
DEVICE = read(P["device"])
QUANTA = read(P["three_mode_results"])
ROUTE = read(P["route"])
G = P["universal_gravity_constant_SI"]
C = P["light_speed_m_per_s"]
R = P["external_xy_station_radius_m"]
D = P["station_center_radius_m"]


def native_mode_profile():
    size = DEVICE["cells_per_axis"]
    coords = np.indices((size,size,size))
    profiles = []
    for axis in range(3):
        mode = np.zeros((size,size,size,3))
        mode[...,axis] = (-1.)**(coords.sum(axis=0)-coords[axis])/size**1.5
        magnetic = np.zeros_like(mode)
        for a in range(3):
            b,c = (a+1)%3,(a+2)%3
            magnetic[...,a] = (np.roll(mode[...,c],-1,b)-mode[...,c]
                               -np.roll(mode[...,b],-1,c)+mode[...,b])
        weight = np.sum(magnetic**2,axis=-1)
        for a in range(3):
            weight += DEVICE["lambda"]*(np.roll(magnetic[...,a],-1,a)-magnetic[...,a])**2
        # Excess oscillator energy has equal electric and magnetic contributions.
        profiles.append(.5*(np.sum(mode**2,axis=-1)+weight/weight.sum()))
    np.testing.assert_allclose(profiles,np.full_like(profiles,1/size**3),rtol=2e-14,atol=0)
    return float(profiles[0].ravel()[0])


def fields(sites,mass):
    eye = np.eye(3)
    answer = []
    for direction in eye[:2]:
        offsets = R*direction - sites
        answer.append(G*mass*sum((offsets @ direction)/np.linalg.norm(offsets,axis=1)**3))
    return np.array(answer)


def support_response(stress_integral):
    # Independent integration of the compact stress density over the source.
    # F(r) proportional to (1-r²/b²)^4 with integral stress_integral [J m²].
    b = .5*D
    xr,wr = np.polynomial.legendre.leggauss(20)
    mu,wu = np.polynomial.legendre.leggauss(20)
    phi = 2*np.pi*np.arange(48)/48
    radius = b*(1+xr[:,None,None])/2
    mu = mu[None,:,None]
    x = radius*np.sqrt(1-mu**2)*np.cos(phi)
    y = radius*np.sqrt(1-mu**2)*np.sin(phi)
    z = radius*mu + np.zeros_like(x)
    dv = wr[:,None,None]*(b/2)*wu[None,:,None]*(2*np.pi/len(phi))*radius**2
    w = 1-radius**2/b**2
    norm = stress_integral/np.sum(dv*w**4*np.ones_like(x))
    trace = norm*(-16*w**3/b**2+48*(y**2+z**2)*w**2/b**4)
    kx = (R-x)/((R-x)**2+y*y+z*z)**1.5
    ky = (R-y)/((R-y)**2+x*x+z*z)**1.5
    return G/C**2*np.sum(dv*trace*(kx-ky))


def calculate():
    cell_fraction = native_mode_profile()
    f = QUANTA["frequency_Hz"]
    packet = DEVICE["Planck_Js"]*f
    mass = packet/C**2
    p = ROUTE["survival_at_analysis"]*P["capture_probability_given_arrival"]
    np.testing.assert_equal(P["capture_probability_given_arrival"],1)
    pair = p*p
    gated = 2*ROUTE["net_control_work_signal_minus_blank_J"]
    ledger = {
        "source":-2*packet,
        "switch_reserve":-gated,
        "cold_loss":2*ROUTE["cold_loss_gain_signal_minus_blank_J"],
        "recovered_to_central_reservoir":2*p*(1-p)*packet,
        "retained_pair_stations":2*pair*packet}
    assert abs(math.fsum(ledger.values())) < 2e-37
    x = np.array([[D,0.,0.],[-D,0.,0.]])
    y = np.array([[0.,D,0.],[0.,-D,0.]])
    ax, ay = fields(x,mass),fields(y,mass)
    contrast = float((ax[0]-ax[1])-(ay[0]-ay[1]))
    exact = 2*G*mass*((R-D)**-2+(R+D)**-2-2*R/(R**2+D**2)**1.5)
    np.testing.assert_allclose(exact,contrast,rtol=2e-14)
    approx = 18*G*mass*D**2/R**4
    # Difference quadrupole in the STF convention 3 x_i x_j - r² I.
    def quadrupole(sites):
        return mass*sum(3*np.outer(u,u)-np.dot(u,u)*np.eye(3) for u in sites)
    qdiff = quadrupole(x)-quadrupole(y)
    np.testing.assert_allclose(qdiff,6*mass*D**2*np.diag([1.,-1.,0.]),atol=0)
    s = contrast*C**2*R**4/(9*G)
    stress = float(support_response(s))
    np.testing.assert_allclose(stress,-contrast,rtol=5e-11)
    stats = P["statistical_acceleration_comparator_m_per_s2"]
    return {"carrier_Hz":f,"packet_J":packet,"packet_kg":mass,"cell_energy_fraction":cell_fraction,
            "packet_uniform_weight_N":mass*P["uniform_lab_g_m_per_s2"],
            "whole_sealed_box_delta_monopole_kg":0.,
            "whole_sealed_box_delta_uniform_weight_N":0.,
            "accepted_pair_probability":pair,"failed_doublet_probability":1-pair,
            "mean_energy_deltas_per_doublet_J":ledger,
            "accepted_pair_source_quadrupole_difference_diagonal_kg_m2":np.diag(qdiff).tolist(),
            "X_stations_inward_x_y_accepted_m_per_s2":ax.tolist(),
            "Y_stations_inward_x_y_accepted_m_per_s2":ay.tolist(),
            "accepted_pair_double_difference_m_per_s2":contrast,
            "all_starts_double_difference_m_per_s2":contrast*pair,
            "leading_quadrupole_approximation_m_per_s2":approx,
            "leading_relative_error":(approx-contrast)/contrast,
            "centered_pressure_potential_integral_canceling_signal_J_m2":s,
            "support_counterexample_direct_acceleration_m_per_s2":stress,
            "stats_over_accepted_signal":stats/contrast,"stats_over_all_starts":stats/(contrast*pair),
            "parasitic_active_mass_L1_sufficient_for_below_half_signal_kg":
                contrast*(R-P["enclosure_radius_m"])**2/(4*G)}


def verify(actual,saved):
    if isinstance(actual,dict):
        assert actual.keys()==saved.keys()
        for key in actual:
            verify(actual[key],saved[key])
    else:
        np.testing.assert_allclose(actual,saved,rtol=2e-10,atol=0.)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = calculate()
    if args.check:
        verify(data,read("results.json"))
        print("3700 closed doublet ledger, exterior field and self-balanced stress verified")
    else:
        print(json.dumps(data,indent=2,allow_nan=False))
