"""Nickel one-phonon displacement readout; design calculations are separate from data."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def bilinear(x, matrix, y):
    return sum(x[i] * matrix[i][j] * y[j] for i in range(3) for j in range(3))


def results():
    lattice_a = 3.5238
    thickness_nm = 20
    pump_j_m2 = 56
    elementary_charge = 1.602176634e-19
    atoms_m2 = 4 * thickness_nm * 1e-9 / (lattice_a * 1e-10) ** 3
    momentum = math.sqrt(3300 * (3300 + 2 * 510.99895))
    wavelength_a = 12.3984198433 / momentum
    q0 = (2.2, 1.8, 0)
    g = 2
    q_parallel = math.hypot(*q0[:2]) * 2 * math.pi / lattice_a
    k = 2 * math.pi / wavelength_a
    q_z = -(q_parallel**2) / (k + math.sqrt(k*k - q_parallel*q_parallel))
    c = [[1.1, .15, .23], [.15, .8, -.07], [.23, -.07, 1.4]]
    assert min(c[i][i] - sum(abs(c[i][j]) for j in range(3) if i != j)
               for i in range(3)) > 0
    z = (0, 0, 1)
    points = [(*q0[:2], k_z) for k_z in (-g, 0, g)]
    j_minus, j0, j_plus = [bilinear(q, c, q) for q in points]
    reconstructed = (j_minus + j_plus - 2*j0) / (2*g*g)
    cross = (j_plus-j_minus)/(4*g)
    assert math.isclose(reconstructed, c[2][2])
    assert math.isclose(cross, bilinear(q0, c, z))
    c_other = [row[:] for row in c]
    c_other[2][2] += 2.5
    for q in (q0, (1, 4, 0), (0, -.2, 0)):
        assert bilinear(q, c, q) == bilinear(q, c_other, q)
    # Fixed-reference measurements J0,J+ alone do not separate cross and zz.
    perturbed = [row[:] for row in c]
    perturbed[2][2] += .1
    perturbed[0][2] -= g*.1/(2*q0[0])
    perturbed[2][0] = perturbed[0][2]
    assert math.isclose(bilinear(points[2], c, points[2]),
                        bilinear(points[2], perturbed, points[2]))
    assert math.isclose(bilinear(q0, c, q0), bilinear(q0, perturbed, q0))
    assert not math.isclose(bilinear(points[0], c, points[0]),
                            bilinear(points[0], perturbed, points[0]))
    return {
        "source_text_inputs": {"Ni_thickness_nm": thickness_nm, "pump_J_m2": pump_j_m2,
                               "electron_keV": 3300, "NBS_bulk_Ni_angstrom": lattice_a},
        "incident_budget_nominal": {"atoms_per_square_m": float(f"{atoms_m2:.10g}"),
                                    "eV_per_atom": round(pump_j_m2/atoms_m2/elementary_charge, 10)},
        "proposed_geometry": {"Q0_rlu": q0, "g_rlu": g, "Q_parallel_Ainv": round(q_parallel, 9),
                              "electron_wavelength_A": round(wavelength_a, 10),
                              "normal_incidence_ewald_Qz_Ainv": round(q_z, 9),
                              "relative_squared_axial_sensitivity": round((q_z/q_parallel)**2, 12)},
        "synthetic_covariance_test": {"Qminus_Q0_Qplus_intensities": [round(t, 9) for t in (j_minus, j0, j_plus)],
                                      "reconstructed_zz": round(reconstructed, 12),
                                      "reconstructed_q0_C_z": round(cross, 12),
                                      "one_tilt_ambiguous": True}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(results(), ensure_ascii=False, indent=2) + "\n").encode()
    dest = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert dest.read_bytes() == payload
    else:
        dest.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
