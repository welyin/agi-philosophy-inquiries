"""Two-photon annihilation in a finite Wilson band, including the filled negative modes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAULI = [np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1.,-1.])]
ALPHA = [np.kron(PAULI[0], s) for s in PAULI]
BETA = np.kron(PAULI[2], np.eye(2))


def orbital_move(mask, out, inc):
    if not mask & (1 << inc):
        return None
    removed = mask ^ (1 << inc)
    if removed & (1 << out):
        return None
    swaps = (mask & ((1 << inc)-1)).bit_count() + (removed & ((1 << out)-1)).bit_count()
    return removed | (1 << out), (-1)**swaps


def transitions(mask, vertices):
    states = {}
    for out, inc, element in vertices:
        moved = orbital_move(mask, out, inc)
        if moved is not None:
            state, sign = moved
            states[state] = states.get(state, 0.) + sign * element
    return states


def evaluate(s, t, reg):
    m = s["mass_rest_gap_half"]
    q = 2*np.pi*s["photon_z_mode"]/s["box_cells"]
    momenta = [-q, 0., q]
    hamiltonians = [t*np.sin(k)*ALPHA[2] + (m+reg*(1-np.cos(k)))*BETA for k in momenta]
    eig = [np.linalg.eigh(h) for h in hamiltonians]
    # Use a common lab spin frame for the external band/vacancy.
    permutation = [2,3,0,1]
    eig[1] = (np.array([-m,-m,m,m]), np.eye(4)[:,permutation])
    energies = np.concatenate([system[0] for system in eig])
    sea = sum(1 << i for i, value in enumerate(energies) if value < 0)
    def vertices(step, pol):
        operators = []
        for inc in range(3):
            out = inc - step
            if out not in range(3):
                continue
            block = eig[out][1].conj().T @ (t*ALPHA[pol]) @ eig[inc][1]
            operators.extend((4*out+i, 4*inc+j, block[i,j]) for i in range(4)
                             for j in range(4) if abs(block[i,j]) > 1e-14)
        return operators
    def full_amp(pol_plus, pol_minus):
        kernel = np.zeros((2,2), dtype=complex)
        for a in range(2):
            for b in range(2):
                initial, initial_sign = orbital_move(sea, 6+a, 4+b)
                for first, second in ((vertices(1,pol_plus),vertices(-1,pol_minus)),
                                      (vertices(-1,pol_minus),vertices(1,pol_plus))):
                    for mid, step_amp in transitions(initial,first).items():
                        end_amp = transitions(mid,second).get(sea, 0.)
                        if abs(end_amp * step_amp) < 1e-14:
                            continue
                        cost = sum(e * (((mid >> i)&1)-((sea >> i)&1))
                                   for i,e in enumerate(energies))
                        kernel[b,a] += initial_sign*step_amp*end_amp/(m-cost)
        return kernel
    expected_abs = 2*t**3*np.sin(q)/(np.linalg.eigvalsh(hamiltonians[2])[-1]**2)
    matrices = []
    for i in range(2):
        for j in range(2):
            fock = full_amp(i,j)
            # Spatial Wilson seagull is diagonal beta for i=j; its interband element at rest is zero.
            analytic = -(t**2)*(ALPHA[j] @ np.linalg.solve(hamiltonians[0], ALPHA[i])
                                 + ALPHA[i] @ np.linalg.solve(hamiltonians[2], ALPHA[j]))
            np.testing.assert_allclose(fock, analytic[2:, :2], atol=2e-13)
            sign = int(i==0 and j==1)-int(i==1 and j==0)
            np.testing.assert_allclose(fock, 1j*sign*expected_abs*np.eye(2), atol=2e-13)
            matrices.append(fock)
    # Normalized trace combination of the two physical fermion promotions.
    port_vector = np.array([np.trace(matrix)/np.sqrt(2.) for matrix in matrices])
    spin_photon_coeff = np.linalg.norm(port_vector)
    normalized = port_vector / spin_photon_coeff
    target = np.array([0.,1.,-1.,0.])/np.sqrt(2.)
    assert abs(np.vdot(target,normalized)) > 1-1e-12
    return {"soft_inverse_inertia": t*t/m+reg, "signed_xy_kernel_over_i": expected_abs,
            "rest_mass_times_kernel": m*expected_abs,
            "two_mode_matrix_element_norm": spin_photon_coeff *
            s["field_charge_squared_times_electric_stiffness"]/(2*m*s["box_cells"]**3)}


def calculate():
    s = json.loads((HERE / "inputs.json").read_bytes())
    m = s["mass_rest_gap_half"]
    q = 2*np.pi*s["photon_z_mode"]/s["box_cells"]
    assert abs(2*s["photon_speed"]*np.sin(q/2)-m) < 1e-13
    w = 1-np.cos(s["calibration_k_z"])
    energies = np.array(s["calibration_positive_band_energies"])
    a,b = np.linalg.solve(np.column_stack((2*w,w**2)),energies**2-m**2)
    reg = (-m+math.sqrt(m*m+4*(a+b)))/2
    t = math.sqrt(a-m*reg)
    result = evaluate(s,t,reg)
    other = s["other_regulator_same_soft_inertia"]
    comp = evaluate(s, math.sqrt(a-m*other), other)
    assert abs(comp["soft_inverse_inertia"]-result["soft_inverse_inertia"]) < 1e-12
    # Symmetric local lattice curl has axial Fourier momentum sin(q).
    k = np.array([0., 0., np.sin(q)])
    ex, ey = np.eye(3)[:2]
    double_vertex = m*(ex @ np.cross(-k,ey) + ey @ np.cross(k,ex))
    np.testing.assert_allclose(double_vertex,2*m*np.sin(q))
    coefficient = s["optional_local_pseudoscalar_contact"]
    relative_contact_strength = (1 + coefficient * double_vertex /
                                 result["signed_xy_kernel_over_i"])**2
    return {"calibrated_hopping_and_wilson": [t,reg], "photon_q": q,
            "same_full_free_spectrum_and_charge_contact_strength_ratio": relative_contact_strength,
            "selected": result, "same_soft_inertia_alternative": comp,
            "strength_ratio_alternative_over_selected":
                (comp["signed_xy_kernel_over_i"]/result["signed_xy_kernel_over_i"])**2}


def check(a,b):
    assert a.keys()==b.keys()
    for key in a:
        if isinstance(a[key],dict):
            check(a[key],b[key])
        else:
            np.testing.assert_allclose(a[key],b[key],atol=1e-15,rtol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    values=calculate()
    dest=HERE/"results.json"
    if parser.parse_args().check:
        check(values,json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    print("3264: physical filled-mode two-photon amplitude equals the calibrated band prediction")
