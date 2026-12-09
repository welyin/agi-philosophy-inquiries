"""Trap-curvature reciprocity, work-spectrum free energy and finite-width force ambiguity."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sig(value):
    return float(f"{float(value):.10g}")


def microscopic(z, lam):
    # Finite Dirichlet grid, h=m=1 and Q=lambda*r^2/4 in dimensionless units.
    n = z["relative_grid_nodes"]
    interval = z["relative_coordinate_interval"]
    r = np.linspace(*interval, n+2)[1:-1]
    dx = r[1]-r[0]
    kinetic = z["kinetic_coefficient"]/dx**2
    base = np.diag(np.full(n,2*kinetic)) + np.diag(np.full(n-1,-kinetic),1) + np.diag(np.full(n-1,-kinetic),-1)
    base += np.diag(lam*r**2/4 + z["coulomb_coefficient"]/r + z["quartic_coefficient"]*(r-1.1)**4)
    branch = np.diag(z["spin_potential_amplitude"]/r**3)
    t = z["dimensionless_temperature"]
    out = []
    for sign in [-1,1]:
        e,v = np.linalg.eigh(base + sign*branch)
        logweights = -(e-e.min())/t
        weights = np.exp(logweights)
        free = e.min()-t*np.log(weights.sum())
        weights /= weights.sum()
        moments = (abs(v)**2).T @ r**2
        out.append((e,v,weights,free,weights @ moments))
    (em,um,p,am,rm),(ep,up,q,ap,rp) = out
    transitions = abs(up.T @ um)**2
    work = ep[:,None]-em[None,:]
    probs = transitions*p[None,:]
    # Gibbs factor cancels before exponentiation; this is valid even for tiny input tails.
    weighted = transitions * (np.exp(-(ep-em.min())/t)[:,None] / np.exp(-(em-em.min())/t).sum())
    reconstructed = -t*np.log(weighted.sum())
    assert np.isclose(probs.sum(),1) and np.isclose(reconstructed,ap-am)
    return {"gap":ap-am,"size":rp-rm,"mean_work":np.sum(probs*work),"ground_gap":ep[0]-em[0]}


def mechanics(dataset):
    z = dataset["finite_quantum_model"]
    lower,upper = z["lambda_endpoints"]
    n = z["simpson_intervals"]
    assert n%2 == 0
    rows = [microscopic(z,lam) for lam in np.linspace(lower,upper,n+1)]
    periods = np.array([r["size"] for r in rows])
    avg = (periods[0]+periods[-1]+4*periods[1:-1:2].sum()+2*periods[2:-1:2].sum())/(3*n)
    spectral = 4*(rows[-1]["gap"]-rows[0]["gap"])/(upper-lower)
    mean_only = 4*(rows[-1]["mean_work"]-rows[0]["mean_work"])/(upper-lower)
    assert abs(avg-spectral)<1e-7 and abs(mean_only-spectral)>1e-4
    return {"mean_square_change_by_direct_quadrature":sig(avg),
            "mean_square_change_by_free_energy_endpoints":sig(spectral),
            "naive_estimate_using_arithmetic_mean_work":sig(mean_only),
            "middle_work_mean_minus_free_energy":sig(rows[n//2]["mean_work"]-rows[n//2]["gap"])}


def micromotion(data, nu, h):
    inputs = data["controlled_micromotion_test"]
    d0,d1,d2 = inputs["clamped_centres_um"]
    radius = inputs["uniform_phase_peak_nm"]*1e-3
    length = inputs["polynomial_scale_um"]
    poly = np.poly1d(np.poly([(x-d1)/length for x in [d0,d1,d2]]))
    variance = (radius/length)**2/2
    patch = poly - .5*variance*np.polyder(poly,2)
    angles = 2*np.pi*np.arange(inputs["phases"])/inputs["phases"]
    def averages(d):
        x = radius/d
        energy_factor = (2+x*x)/(2*(1-x*x)**2.5)
        force_factor = (2+3*x*x)/(2*(1-x*x)**3.5)
        return nu*(d1/d)**3*energy_factor, 3*nu*(d1/d)**3*force_factor/d
    middle_force = averages(d1)[1]
    epsilon = -inputs["target_fractional_increase_middle_force"]*middle_force*length/(nu*np.polyder(poly)(0))
    out = {}
    for d in [d0,d1,d2,inputs["unfitted_holdout_um"]]:
        r = d+radius*np.cos(angles)
        x = (r-d1)/length
        base = nu*(d1/r)**3
        base_force = 3*base/r
        extra = nu*epsilon*patch(x)
        extra_force = -nu*epsilon*np.polyder(patch)(x)/length
        theory,force = averages(d)
        assert np.isclose(base.mean(),theory,rtol=1e-12)
        assert np.isclose(base_force.mean(),force,rtol=1e-12)
        if d in [d0,d1,d2]:
            assert abs(extra.mean())<1e-15
        out[str(d)] = {"base_averaged_gap_mHz":sig(theory*1000),
                       "extra_averaged_gap_mHz":sig(extra.mean()*1000) if abs(extra.mean())>1e-15 else 0,
                       "base_averaged_force_N":sig(h*force*1e6),
                       "alternative_averaged_force_N":sig(h*(force+extra_force.mean())*1e6)}
    x = radius/d1
    return {"settings":out,"middle_spectral_average_over_point_gap":sig((2+x*x)/(2*(1-x*x)**2.5)),
            "middle_force_average_over_point_force":sig((2+3*x*x)/(2*(1-x*x)**3.5)),
            "selected_perturbation_dimensionless":sig(epsilon)}


def calculate(d):
    c = d["physical_constants"]
    h,kb,m = c["h_J_s"],c["k_B_J_K"],c["Sr88_mass_u"]*c["atomic_mass_unit_kg"]
    nu = 4*d["reported_scale_only"]["xi_over_2pi_mHz_nominal"]*1e-3
    spec = d["illustrative_spectral_scale"]
    wref = 2*math.pi*spec["axial_reference_MHz"]*1e6
    l0,l1 = [(2*math.pi*f*1e6)**2 for f in spec["endpoints_MHz"]]
    shift = nu*(l1-l0)/wref**2
    error = 4*h*2*spec["maximum_endpoint_gap_error_Hz"]/(m*(l1-l0))
    therm = d["thermal_example"]
    return {"micromotion_test":micromotion(d,nu,h),"thermal_anharmonic_finite_model":mechanics(d),
            "designed_two_endpoint_scale":{"signed_gap_change_mHz":sig(shift*1000),
                 "implied_interval_average_squared_separation_difference_m2":sig(4*h*shift/(m*(l1-l0))),
                 "worst_case_halfwidth_from_two_endpoint_gaps_m2":sig(error)},
            "conditional_work_mean_minus_free_energy_frequency_ceiling_Hz":sig(h*therm["hypothetical_support_width_Hz"]**2/(8*kb*therm["kelvin"]))}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    answer=calculate(read(HERE/"independent_inputs.json"))
    path=HERE/"independent_results.json"
    if args.check:
        assert read(path)==answer
        print("3832 independent: verified")
    else:
        path.write_text(json.dumps(answer,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
