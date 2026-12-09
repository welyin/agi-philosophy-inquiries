"""Independent four-probe acceleration and a two-radius support-deformation test."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def radial_contrast(probe_radius, locations, weights):
    axes = np.eye(3)[:2]
    projections = []
    for axis in axes:
        inward = []
        for side in (-1,1):
            direction = side*axis
            separation = locations - probe_radius*direction
            acceleration = np.sum(weights[:,None]*separation /
                                  np.linalg.norm(separation,axis=1)[:,None]**3,axis=0)
            inward.append(np.dot(-direction,acceleration))
        projections.append(sum(inward)/2)
    return projections[0]-projections[1]


def quadrature_shell(radius):
    u,weights = np.polynomial.legendre.leggauss(18)
    phi = 2*np.pi*np.arange(48)/48
    transverse = np.sqrt(1-u**2)
    vectors = np.stack([transverse[:,None]*np.cos(phi),
                        transverse[:,None]*np.sin(phi),
                        u[:,None]*np.ones_like(phi)],axis=-1).reshape(-1,3)
    return radius*vectors, np.repeat(weights,48)/(2*48)


def quadrupole(probe_radius, dx, dy, shell_radius):
    positions = np.array([[dx,0,0],[-dx,0,0],[0,dy,0],[0,-dy,0]])
    mass = np.array([1.,1.,-1.,-1.])
    if shell_radius == 0:
        return radial_contrast(probe_radius,positions,mass)
    offsets, shell_weights = quadrature_shell(shell_radius)
    locations = (positions[:,None,:]+offsets).reshape(-1,3)
    weights = (mass[:,None]*shell_weights).ravel()
    return radial_contrast(probe_radius,locations,weights)


def calculate():
    setup = load(HERE/"inputs.json")
    device = load(HERE/setup["device"])
    route = load(HERE/"../3697/inputs.json")
    loss = load(HERE/"../3695/inputs.json")["common_population_lifetime_s"]
    h = device["Planck_Js"]
    f = device["f0_Hz"]*math.sqrt(8*(1+4*device["lambda"]))
    c, gravity = setup["light_speed_m_per_s"], setup["universal_gravity_constant_SI"]
    particle_mass = h*f/c**2
    d = setup["station_center_radius_m"]
    outer, inner = setup["external_xy_station_radius_m"], 0.03
    shell_radius = setup["spherical_station_radius_m"]
    moving_mass, shift = 0.001, 1e-6
    assert d+shift+shell_radius < setup["enclosure_radius_m"] < min(inner,outer)
    flight = sum(route["angles_pi_units"])/(2*route["link_frequency_Hz"])
    acceptance = (setup["capture_probability_given_arrival"]*math.exp(-flight/loss))**2
    def signal(r):
        return gravity*particle_mass*quadrupole(r,d,d,shell_radius)
    def moving_stations(r):
        # x-out/y-in configuration compared to x-in/y-out, four positive masses.
        axes = np.eye(3)
        def position_set(rx,ry):
            return np.array([rx*axes[0],-rx*axes[0],ry*axes[1],-ry*axes[1]])
        pos = position_set(d+shift,d-shift)
        neg = position_set(d-shift,d+shift)
        assert np.all(pos.mean(axis=0)==0) and np.all(neg.mean(axis=0)==0)
        return gravity*moving_mass*(radial_contrast(r,pos,np.ones(4))-
                                    radial_contrast(r,neg,np.ones(4)))
    outer_signal, inner_signal = signal(outer), signal(inner)
    for radius in (outer,inner):
        explicit = 2*((radius-d)**-2+(radius+d)**-2
                      -2*radius/(radius**2+d**2)**1.5)
        np.testing.assert_allclose(quadrupole(radius,d,d,0),explicit,rtol=1e-12)
        np.testing.assert_allclose(quadrupole(radius,d,d,shell_radius),explicit,rtol=1e-12)
    rare = outer_signal/moving_stations(outer)
    fake_inner = rare*moving_stations(inner)
    return {
        "original_frequency_Hz":f,"one_excitation_mass_kg":particle_mass,
        "outer_probe_m":outer,"inner_probe_m":inner,"source_radius_m":d,
        "independent_shell_radius_m":shell_radius,
        "two_stored_excitations_gravitational_contrast_m_s2":[outer_signal,inner_signal],
        "double_deposit_acceptance":acceptance,
        "all_exposure_contrast_with_common_rejections_m_s2":[acceptance*outer_signal,acceptance*inner_signal],
        "radius_contrast_ratio_inner_to_outer":inner_signal/outer_signal,
        "support_alternative":{
            "station_mass_kg":moving_mass,"finite_position_change_m":shift,
            "four_mass_probability_to_match_outer":rare,
            "probability_to_match_all_exposure_outer":acceptance*rare,
            "inner_acceleration_m_s2_at_that_probability":fake_inner,
            "inner_relative_difference":fake_inner/inner_signal-1,
        },
        "comparison_to_Westphal_2020_preprint_statistical_scale":{
            "published_comparator_m_s2":4e-12,
            "ratio_to_fully_stored_outer_signal":4e-12/outer_signal,
            "all_repetitions_linear_energy_per_one_loaded_station_at_this_ratio_J":
                h*f*4e-12/outer_signal,
        },
    }


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=3e-10,atol=0.)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        compare(result,load(HERE/"independent_results.json"))
        print("3700 four-probe field, extended spherical sources and support mimic checked")
    else:
        print(json.dumps(result,indent=2))
