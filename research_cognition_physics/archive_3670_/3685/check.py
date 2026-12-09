"""Inclusive shear from conversion, using the charged orbitals of round 3683."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("weak_orbitals", HERE.parent/"3683/independent_check.py")
ports = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ports)
read = ports.read


def angular_grid():
    mu, weights = np.polynomial.legendre.leggauss(12)
    phi = 2*np.pi*np.arange(24)/24
    xy = np.sqrt(1-mu[:,None]**2)
    coords = np.broadcast_arrays(xy*np.cos(phi),xy*np.sin(phi),mu[:,None])
    return np.stack(coords,axis=-1).reshape(-1,3), np.repeat(weights/48,24)


def lattice(weights,masses,E,B,vector,axial):
    direction, measure = angular_grid()
    al,eta,beta = ports.generators()
    eye = np.eye(8)
    ordinary = (eye+1j*eta[0]@eta[1])/2
    gamma5 = -1j*al[0]@al[1]@al[2]
    rate = np.zeros(2)
    moment = np.zeros(2)
    error = 0.0
    for j,mass in enumerate(masses):
        speed = math.sqrt(1-(mass/E)**2)
        radius = E*speed
        xi = radius*direction
        z = xi/(2*B)
        c = np.sqrt(1-z*z)
        jac = 1/c.prod(axis=1)
        h = mass*beta+np.einsum("ni,ijk->njk",xi*c,al)+np.einsum("ni,ijk->njk",xi*z,eta)
        plus, minus = (eye+h/E)/2, (eye-h/E)/2
        force = speed**2*(direction[:,0]**2-direction[:,1]**2)
        if j==0:
            g = ordinary@(vector*eye-axial*gamma5)+(eye-ordinary)*math.sqrt(weights[0])
        else:
            g = math.sqrt(weights[j]/2)*eye
        for axis in range(2):
            op = (al[(axis+1)%3]-1j*al[(axis+2)%3])@g
            projected = plus@op@minus
            intensity = np.sum(abs(projected)**2,axis=(1,2))
            weighted = (3/8)*speed*measure*jac*intensity
            rate[axis] += weighted.sum()
            moment[axis] += weighted@force
        max_op = 2*np.linalg.norm(g,ord=2)
        dproj = (radius**2/(2*B)+radius**3/(4*B**2))/(2*E)
        jbound = (1-(radius/(2*B))**2)**(-1.5)
        error += (3/8)*speed*max_op**2*(32*dproj*jbound+8*(jbound-1))
    return rate,moment,error


def calculate():
    cfg = read(HERE/"inputs.json")
    weak = read(HERE/cfg["weak_results"])
    weak_inputs = read(HERE/cfg["weak_inputs"])
    matter = read(HERE/cfg["matter_inputs"])
    baseline = read(HERE.parent/"3683/inputs.json")
    shear = read(HERE/cfg["shear_device"])["strain"]["gamma"]
    W = cfg["sum_energy_MeV"]
    E = W/2
    masses = np.array(weak["mass_MeV"])
    weights = np.array(weak["weight_endpoints"])
    speed = np.sqrt(1-(masses/E)**2)
    count_row = speed*(3-speed**2)/2
    shear_row = speed**5/10
    inv = np.linalg.inv(np.vstack([np.ones(3),count_row,shear_row]))
    vec = math.sqrt(2)*baseline["ordinary_mu_vector_per_sqrt2"]
    ax = math.sqrt(2)*baseline["ordinary_mu_axial_per_sqrt2"]
    base_count = vec**2*count_row[0]+ax**2*speed[0]**3
    base_force = (vec**2+ax**2)*shear_row[0]
    total_force = weights@shear_row+base_force
    total_count = weights@count_row+base_count
    data = []
    for w,n,f in zip(weights,total_count,total_force):
        rates,forces,error = lattice(w,masses,E,matter["minimum_hopping_MeV"],vec,ax)
        diff = (forces[0]-forces[1])/2
        assert max(abs(rates-n))<error and abs(diff-f)<error<.001
        data.append({"electromagnetic_band_mass_weights":w.tolist(),
                     "soft_inclusive_count":n,"soft_total_moment":f,
                     "lattice_counts_x_y":rates.tolist(),"lattice_moments_x_y":forces.tolist(),
                     "absolute_lattice_vs_soft_bound":error,
                     "conditional_mean_pair_force_x_MeV":shear*W*diff/rates.mean()})
    # Componentwise upper bound over the whole nonnegative weight simplex.
    _, _, family_error = lattice(np.full(3,weak_inputs["sum_of_extra_vector_weights"]),
                                 masses,E,matter["minimum_hopping_MeV"],vec,ax)
    low_E = baseline["holdout_cm_MeV"]/2
    low_speed = math.sqrt(1-(masses[0]/low_E)**2)
    low_L = low_speed*(3-low_speed**2)/2
    low_ordinary = vec**2*low_L+ax**2*low_speed**3
    low_predictions = []
    for total_moment,n in zip(total_force,total_count):
        inferred = inv@np.array([weak_inputs["sum_of_extra_vector_weights"],
                                  n-base_count,total_moment-base_force])
        low_predictions.append(low_ordinary+low_L*inferred[0])
    # The luminosity estimate uses an absolute error on the total observable,
    # without subtracting any electroweak background from tagged events.
    normalization = weak_inputs["contact_G_MeV_inverse_squared"]**2*W**2/(6*np.pi)
    hbar_c_fm = read(HERE/cfg["shear_device"])["hbar_c_MeV_fm"]
    cross_cm2 = normalization*(hbar_c_fm*1e-13)**2
    stat_width = .001
    n0 = math.ceil(3.3/(2*.05*stat_width**2))
    assert abs(np.diff(total_force)[0])>2*cfg["total_dimensionless_halfwidth"]
    return {"round":3685,"count_row":count_row.tolist(),"quadrupole_row":shear_row.tolist(),
            "ordinary_count":base_count,"ordinary_moment":base_force,"gamma":shear,
            "candidates":data,"endpoint_separation":abs(total_force[0]-total_force[1]),
            "linear_inverse_response_to_shear":inv[:,2].tolist(),
            "conditional_weight_halfwidth_from_shear_only":(abs(inv[:,2])*cfg["total_dimensionless_halfwidth"]).tolist(),
            "uniform_soft_error_for_all_allowed_weights_at_4_MeV":family_error,
            "predicted_inclusive_low_counts_from_high_and_shear":low_predictions,
            "low_count_halfwidth_from_shear_only":low_L*abs(inv[0,2])*cfg["total_dimensionless_halfwidth"],
            "Cs_cm2":cross_cm2,"normalized_exposure_per_orientation":n0,
            "sufficient_luminosity_per_orientation_per_cm2":n0/cross_cm2}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-11,atol=1e-14)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        compare(result,read(HERE/"results.json"))
        print("3685 inclusive mechanical moments, response matrix and exposure verified")
    else:
        print(json.dumps(result,indent=2))
