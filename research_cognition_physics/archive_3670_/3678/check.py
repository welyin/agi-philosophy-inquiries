"""Restricted real photon/electron number-changing collision in the round 3677 cell."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fit_at(kappa, alpha, mass):
    assert 4.6 <= kappa <= 6
    return alpha**3 / mass**2 * (
        0.582814 + kappa*(-0.29842 + kappa*(0.04354-0.0012977*kappa)))


def calculate():
    cfg = load(HERE/"inputs.json")
    box = load(HERE/cfg["box_inputs"])
    data = load(HERE/cfg["box_results"])
    photon = load(HERE/cfg["coupling_inputs"])
    band = load(HERE/cfg["light_mass_inputs"])
    masses = [band["reference_electron_mass_MeV"] * r for r in band["relative_masses"]]
    m = masses[0]
    copies = box["final_dirac_copies_at_three_masses"]
    source = importlib.util.spec_from_file_location("closed_moments", HERE/cfg["box_code"])
    previous = importlib.util.module_from_spec(source)
    source.loader.exec_module(previous)
    binary = data["endpoint"]["binary_only"]
    z0 = binary["z"]
    T_floor = 1.41
    assert T_floor < data["endpoint"]["with_number_changing"]["T_MeV"]
    k0,k1 = cfg["incoming_photon_energy_MeV"]
    p0,p1 = cfg["incoming_electron_momentum_MeV"]
    w0,w1 = cfg["electron_rest_frame_photon_energy_MeV"]
    assert k1*m/(math.hypot(m,p0)+p0) < w0 < w1 < k0*(math.hypot(m,p0)+p0)/m
    alpha = photon["fine_structure"]
    # Integrating w*sigma_fit(w) is exact for the published cubic approximation.
    nodes,weights = np.polynomial.legendre.leggauss(6)
    w_bins = (w0+w1)/2 + (w1-w0)/2*nodes
    w_integral = (w1**2-w0**2)/2
    sigma_fit = np.dot(weights, [w*fit_at(w/m,alpha,m) for w in w_bins])*(w1-w0)/2/w_integral
    sigma_model = cfg["weighted_matching_fraction"]*sigma_fit
    # Lower endpoints of both occupation factors, and analytic p/E integral.
    gamma_integral = (k1-k0)/(math.exp(k1/T_floor)/z0-1)
    elec_integral = (math.hypot(m,p1)-math.hypot(m,p0))/(math.exp(math.hypot(m,p1)/T_floor)/z0+1)
    rate_coefficient = m*m/(2*math.pi**4)*gamma_integral*elec_integral*w_integral/8
    hbar = photon["hbar_MeV_s"]
    H = math.sqrt((8*math.pi/3)*(data["initial_u_MeV4"] + data["spectator_neutrino_u_MeV4"]))/photon["planck_mass_unreduced_MeV"]/hbar
    results = []
    inv_mev2_to_microbarn = cfg["hbar_c_MeV_m"]**2 / 1e-34
    for z in cfg["targets"]:
        temp = previous.increasing_root(lambda t: previous.moments(t,z,masses,copies)[1],
                                       data["initial_u_MeV4"], 1., 2.)
        n,energy,_ = previous.moments(temp,z,masses,copies)
        dn = n-binary["n_MeV3"]
        assert dn > 0 and math.isclose(energy,data["initial_u_MeV4"],rel_tol=1e-13)
        count_bands = [previous.count_in_band(temp,z,lim) for lim in box["photon_count_bands_MeV"]]
        coefficient = rate_coefficient * (1-z)
        time_upper = dn * hbar / (coefficient * sigma_model)
        time_budget = cfg["max_H_times_duration"] / H
        sigma_req = dn * hbar / (coefficient * time_budget)
        results.append(dict(z=z,T_MeV=temp,n_MeV3=n,required_net_events_per_MeV3=dn,
                            required_net_events_in_box=dn*(cfg["periodic_side_m"]/cfg["hbar_c_MeV_m"])**3,
                            count_ratio=count_bands[0]/count_bands[1], net_rate_lower_MeV4=coefficient*sigma_model,
                            time_upper_s=time_upper, H_times_time=H*time_upper,
                            sufficient_weighted_cross_section_microbarn=sigma_req*inv_mev2_to_microbarn))
    return dict(weighted_fit_microbarn=sigma_fit*inv_mev2_to_microbarn,
                fit_at_2p614_microbarn=fit_at(2.614/m,alpha,m)*inv_mev2_to_microbarn,
                assumed_minimum_weighted_microbarn=sigma_model*inv_mev2_to_microbarn,
                hubble_initial_per_s=H,one_percent_hubble_time_s=cfg["max_H_times_duration"]/H,
                photon_threshold_in_electron_rest_frame_MeV=4*m,
                physical_momentum_cell_spacing_MeV=2*math.pi*cfg["hbar_c_MeV_m"]/cfg["periodic_side_m"],
                rows=results)


def agrees(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(agrees(a[k],b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(agrees(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-11)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    if parser.parse_args().check:
        if not agrees(result,load(HERE/"results.json")):
            raise SystemExit("Stored number-changing result differs.")
        print("3678 triplet number production, closed-energy states and clock checked")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
