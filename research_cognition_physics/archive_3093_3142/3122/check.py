"""An internal doublet transfers a balanced force to a local optical branch; static and time tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def axial_green(spring, optical_mass_squared, sites, mesh):
    angles = 2*np.pi*np.arange(mesh)/mesh
    transverse = 4*np.sin(angles/2)**2
    # Exact Fourier integration of the propagation axis, followed by a periodic 2D quadrature.
    radial = np.arccosh(1+(optical_mass_squared+transverse[:,None]+transverse)/2)
    weight = 1/(2*spring*np.sinh(radial))
    return [float(np.mean(weight*np.exp(-distance*radial))) for distance in sites]


def impulse_audit(gamma, spring, mass):
    size = 17
    shifts = np.roll(np.eye(size),1,axis=1)
    d = (2*gamma*np.eye(size) + spring*(2*np.eye(size)-shifts-shifts.T))/mass
    # One-dimensional slice at transverse momentum zero; the same finite-range test works in 3D.
    distance = 3
    for n in range(distance):
        assert np.linalg.matrix_power(d,n)[0,distance]==0
    first = (-1)**distance*np.linalg.matrix_power(d,distance)[0,distance]/(
        mass*math.factorial(2*distance+1))
    eigen,vectors = np.linalg.eigh(d)
    freq=np.sqrt(eigen)
    time=.22
    response = float(np.dot(vectors[0]*vectors[distance],np.sin(freq*time)/freq))/mass
    assert 0 < response < first*time**(2*distance+1)
    return {"time":time,"distance":distance,"first_nonzero_time_power":2*distance+1,
            "leading_coefficient":first,"impulse_displacement":round(response,13)}


def run(data):
    inputs=json.loads((HERE/data["source_spectrum"]).read_bytes())
    sources=[]
    for sample in ("calibration_geometry","held_out_geometry_same_capacitor_and_unaltered_barrier"):
        record=inputs[sample]
        delta_f=math.sqrt(2)*data["displacement_lever"]*record["force_difference"]/record["length"]
        gap=record["first_two_dipole_lines"][0]
        sources.append({"undisturbed_width":record["length"], "excitation_energy":gap,
                        "relative_force_increment":delta_f,"force_increment_per_excitation_energy":delta_f/gap})
    mass, spring, gamma=(data[k] for k in ("mass","spring","interlayer_spring"))
    m2=2*gamma/spring
    sites=data["distances"]
    coarse,fine=[axial_green(spring,m2,sites,n) for n in data["transverse_meshes"]]
    assert max(abs(a/b-1) for a,b in zip(coarse,fine))<4e-6
    reads=[]
    f_a,f_b=[s["relative_force_increment"] for s in sources]
    for r,g in zip(sites,fine):
        continuum=math.exp(-r*math.sqrt(m2))/(4*math.pi*spring*r)
        reads.append({"separation_in_cells":r,"lattice_green":g,"continuum_yukawa":continuum,
                      "connected_excitation_energy_AB_to_order_lever_squared":-f_a*f_b*g,
                      "connected_excitation_energy_AA_to_order_lever_squared":-f_a*f_a*g})
    reciprocal=[]
    for k in data["momenta"]:
        lattice_q2=4*math.sin(k/2)**2
        omega=math.sqrt((2*gamma+spring*lattice_q2)/mass)
        reciprocal.append({"k":k,"optical_frequency":omega,
                           "group_velocity":spring*math.sin(k)/(mass*omega)})
    ratio=sources[1]["force_increment_per_excitation_energy"]/sources[0]["force_increment_per_excitation_energy"]
    assert 1.006 < ratio < 1.012
    # Compact, steady forces on the two layers have exactly zero projection on common translation.
    balanced=np.array([1.,-1.]); acoustic=np.array([1.,1.])/math.sqrt(2)
    assert balanced @ acoustic==0
    return {"correlation_length_in_cells":1/math.sqrt(m2),"sources":sources,"axial_reads":reads,
            "doubled_distance_newton_normalized_ratios":[2*fine[i+1]/fine[i] for i in (0,1)],
            "source_B_to_A_if_read_by_common_A":f_b/f_a,
            "source_B_to_A_if_weighted_only_by_gap":sources[1]["excitation_energy"]/sources[0]["excitation_energy"],
            "force_weight_per_gap_B_over_A":ratio,"frequency_reads":reciprocal,
            "impulse":impulse_audit(gamma,spring,mass)}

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
