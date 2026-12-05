"""Two external force radii on the actual pair of counter-rotating five-level rotors."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_bytes())


def propagate_cold():
    p = np.array([[-.5, math.sqrt(.75)], [math.sqrt(.75), .5]])
    q = np.diag([1., -1.])
    flip = np.array([[0., 1.], [1., 0.]])
    modes = np.arange(-2, 3)
    shift = np.diag(np.ones(4), -1)
    sine = (shift - shift.T)/(2j)
    t = np.pi*CONFIG["force_window_in_pi"]
    kin = CONFIG["two_rotor_kinetic_coefficient"]*modes**2
    interaction = np.kron(np.kron(p, np.eye(2)), sine)
    bare = np.kron(p, np.eye(2))+np.kron(q, flip)
    h = np.kron(bare, np.eye(5)) + np.diag(np.tile(kin, 4))
    h = h + CONFIG["relative_kick_strength"]*interaction
    vals, vecs = np.linalg.eigh(h)
    unitary = (vecs*np.exp(-1j*t*vals)) @ vecs.conj().T
    spin = (np.eye(2)-1j*p)[:,0]/math.sqrt(2)
    init = np.kron(np.kron(spin,[1,0]), np.eye(5)[:,2])
    psi = (unitary @ init).reshape(2,2,5)*np.exp(-1j*kin*CONFIG["free_drift_after_disconnect"])
    full = psi.reshape(4,5)
    heat = psi[:,1,:]
    rho = full.T @ full.conj()
    selected = heat.T @ heat.conj()
    two = shift @ shift
    z = np.trace(rho @ two)
    assert abs(z.imag) < 1e-12
    return modes, two, rho, selected, z.real


def check_sectors(m, two):
    cross = np.kron(two, two.T)
    total = np.add.outer(m,m).ravel()
    radii = {}
    for sector in range(-4,5):
        idx = np.where(total == sector)[0]
        restricted = cross[np.ix_(idx,idx)]
        radius = np.linalg.eigvalsh((restricted+restricted.T)/2)[-1]
        radii[str(sector)] = radius
        assert sector == 0 or radius <= .5+1e-12
    assert abs(radii["0"]-1/math.sqrt(2)) < 1e-12
    rng = np.random.default_rng(2250)
    for _ in range(28):
        v = rng.standard_normal((2,5)) + 1j*rng.standard_normal((2,5))
        v /= np.linalg.norm(v,axis=1)[:,None]
        product = np.kron(v[0],v[1])
        probs = abs(product)**2
        leak = sum(probs[total!=0])
        rhs = (leak+sum(probs[abs(total)==2]))/2
        assert abs(np.vdot(product,cross@product)) <= rhs+1e-12
    return radii


def verify_angle_model(m,rho,z):
    angles = 2*np.pi*np.arange(24)/24
    relative = angles[:,None]-angles[None,:]
    v = np.exp(-1j*relative[:,:,None]*m)
    distribution = np.einsum("abm,mn,abn->ab",v.conj(),rho,v).real/len(angles)**2
    assert distribution.min() >= -1e-15
    assert np.allclose(distribution.sum(axis=0), np.ones(24)/24)
    assert np.allclose(distribution.sum(axis=1), np.ones(24)/24)
    correlation = np.sum(distribution*np.outer(np.cos(2*angles),np.cos(2*angles)))
    assert abs(correlation-z/2) < 1e-13
    return correlation


def radial_response(r, ring_radius, harmonic=2, count=42):
    u = ring_radius/r
    def b(k):
        return math.comb(2*k,k)/4**k
    # Dimensionless force in units G M m_t / a^2 with a the outer radius.
    value = sum((2*k+harmonic+1)*b(k)*b(k+harmonic)*u**(2*k+harmonic)
                for k in range(count))/r**2
    tail = (u**(2*count+harmonic)/r**2
            *((2*count+harmonic+1)/(1-u*u)+2*u*u/(1-u*u)**2))
    phase = 2*np.pi*np.arange(1024)/1024
    force = (1-u*np.cos(phase))/(1-2*u*np.cos(phase)+u*u)**1.5
    separate = np.mean(force*np.cos(harmonic*phase))/r**2
    assert abs(value-separate) < tail+1e-13 and tail < 4e-25
    return value


def trim(value):
    if isinstance(value,dict):
        return {key:trim(item) for key,item in value.items()}
    result = float(f"{float(value):.10g}")
    return result+0.0


def run():
    m, two, rho, selected, z = propagate_cold()
    radii = check_sectors(m,two)
    angular = verify_angle_model(m,rho,z)
    selected_z = np.trace(selected@two).real
    selected_weight = np.trace(selected).real
    lout = .1
    lin = lout*radial_response(2,1)/radial_response(2,.5)
    assert 0<lin<1
    near = lout*radial_response(2,1)
    assert math.isclose(near,lin*radial_response(2,.5))
    far1 = lout*radial_response(4,1)
    far2 = lin*radial_response(4,.5)
    # Both annuli of the same body contribute the same monopole in both models.
    mean = radial_response(4,1,0)+radial_response(4,.5,0)
    cross_tail = 2/100000**2
    maximum_error = cross_tail*(near+max(far1,far2))+cross_tail**2
    f0 = 6.67430e-11*(1e-17)**2/(1e-7)**2
    size = abs(angular*near*(far2-far1))
    return trim({
        "real_z2_all":z,"thermal_three_weight":selected_weight,
        "z2_thermal_three_per_all":selected_z,
        "z2_given_thermal_three":selected_z/selected_weight,
        "relative_shift_numerical_radius_by_total_m":radii,
        "angle_model_force_correlation_in_harmonic_units":angular,
        "inner_ring_modulation_matching_outer_0.1_at_2a":lin,
        "single_station_mean_radial_force_4a_in_F0":mean,
        "single_station_harmonic_near_in_F0":near,
        "far_over_near_force_covariance_ratio_outer":far1/near,
        "far_over_near_force_covariance_ratio_inner":far2/near,
        "far_station_inner_relative_excess":far2/far1-1,
        "near_pair_signed_moment_in_F0_squared":angular*near**2,
        "far_signed_moment_outer_in_F0_squared":angular*near*far1,
        "far_signed_moment_inner_in_F0_squared":angular*near*far2,
        "per_prediction_half_width_limit_in_F0_squared":size/2,
        "wrong_station_bound_in_F0_squared_separation_100000a":maximum_error,
        "illustrative_F0_newton":f0,
        "illustrative_difference_in_square_newtons":size*f0**2,
    })


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    blob=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if cli.parse_args().check:
        if path.read_bytes()!=blob:
            raise SystemExit("2250 independent results differ")
    else:
        path.write_bytes(blob)
    print("2250 independent",hashlib.sha256(blob).hexdigest()[:12])
