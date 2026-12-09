"""A closed pair of distinguishable hard-core ring rotors with a dynamical radius."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def revival(data):
    modes = np.array(data["paired_modes"])
    k, n = modes.T
    energies = (k*k+n*n)/4
    swap = (-1.)**(k+n+1)
    radius = data["reference_radius"]
    time = 4*np.pi*radius**2
    np.testing.assert_allclose(np.exp(-1j*time*energies/radius**2), -swap, atol=1e-13)
    # Orthogonal retained partners flag the four angular modes. The reduced joint
    # fidelity with the ideal pure output is averaged over a frozen radius mixture.
    weights = np.array([1., 2., 3., 4.])/10
    def fidelity(r):
        return abs(np.dot(weights, -swap*np.exp(-1j*time*energies/r**2)))**2
    tolerance = data["radius_tolerance"]
    return {"ideal_swap_time":time,"relative_radius_half_width":tolerance,
            "fixed_radius_joint_fidelity":round(fidelity(radius),12),
            "unread_two_radius_joint_fidelity":round(sum(
                fidelity(radius*(1+e))/2 for e in (-tolerance,tolerance)),10),
            "second_arm_swap_time_at_same_opening": time*data["other_arm_length_ratio"]**2}


def coulomb_matrix(count):
    n = np.arange(1,count+1)
    difference, total = abs(n[:,None]-n), n[:,None]+n
    harmonic = np.r_[0.,np.cumsum(1/np.arange(1.,2*count,2))]
    return np.where(difference%2==0, 2*(harmonic[total//2]-harmonic[difference//2])/np.pi, 0.)


def bound_pair(radius, strength, count):
    kinetic = np.diag(np.arange(1,count+1)**2/(4.*radius**2))
    potential = -strength*coulomb_matrix(count)/radius
    levels, directions = np.linalg.eigh(kinetic+potential)
    force = directions.T @ ((2*kinetic+potential)/radius) @ directions
    gap = levels[1]-levels[0]
    return gap, force[1,1]-force[0,0]


def radial_work_test(data):
    lo,hi=data["radial_interval"]
    nodes,weights=np.polynomial.legendre.leggauss(96)
    radius=(lo+hi+(hi-lo)*nodes)/2
    # Probability weight of the real normalized Dirichlet radial wavefunction
    # after the unitary radial measure transform.
    probabilities=weights*np.sin(np.pi*(radius-lo)/(hi-lo))**2
    np.testing.assert_allclose(sum(probabilities),1.)
    n1,n2=data["radial_angular_quantum_jump"]
    cost=(n2**2-n1**2)/4
    angular_energy=cost*np.dot(probabilities,radius**-2)
    boost=np.sqrt(2*data["radial_mass"]*angular_energy)
    return {"equal_energy_added_to_radial_or_angular":round(angular_energy,10),
            "radial_momentum_increment":round(boost,10),
            "extra_radial_force_if_angular_storage":round(2*cost*np.dot(probabilities,radius**-3),10),
            "extra_radial_force_if_radial_storage":0.}


def run(data):
    radius=data["reference_radius"]
    strength=data["coulomb_strength"]
    readings=[]
    for count in data["mode_cutoffs"]:
        gap, force=bound_pair(radius,strength,count)
        step=2e-5
        line_plus=bound_pair(radius+step,strength,count)[0]
        line_minus=bound_pair(radius-step,strength,count)[0]
        assert abs(force+(line_plus-line_minus)/(2*step)) < 3e-7
        readings.append((gap,force))
    np.testing.assert_allclose(readings[-1],readings[-2],atol=1e-6,rtol=0)
    gap,force=readings[-1]
    first_order_shift=-strength*(2/(3*np.pi))/radius
    return {"swap":revival(data),"bare_motion_and_relative_confinement_log_weights":[2.,2.],
            "fractional_gear_weight_ratio_for_two_ring_sizes":1.,
            "fixed_absolute_travel_weight_ratio":1/data["other_arm_length_ratio"],
            "coulomb_relative_gap":round(gap,9),
            "coulomb_relative_force_increment":round(force,9),
            "coulomb_relative_log_weight":round(radius*force/gap,8),
            "center_motion_log_weight_in_same_interacting_ring":2.,
            "relative_gap_first_order_correction":first_order_shift,
            "radial_work":radial_work_test(data)}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
