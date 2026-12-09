"""Fixed-center one-electron exchange, derivative force and free nuclear spectrum."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import laguerre, legendre

HERE = Path(__file__).resolve().parent


def gram(basis, weight):
    return basis.T @ (weight[:, None] * basis)


def electronic_blocks(n_rad, n_ang, parity):
    # y=2*(xi-1). The Gauss-Laguerre weight supplies exp(-y).
    y, wy = laguerre.laggauss(n_rad + 3)
    xi = 1 + y / 2
    phi = laguerre.lagvander(y, n_rad - 1)
    derivatives = np.zeros_like(phi)
    for n in range(1, n_rad):
        derivatives[:, n] = -np.sum(phi[:, :n], axis=1)
    dphi = 2*derivatives - phi
    # The common dxi/dy factor cancels in the generalized eigenproblem.
    z, wz = legendre.leggauss(2*n_ang + 5)
    orders = np.arange(parity, 2*n_ang, 2)
    angular = legendre.legvander(z, int(orders[-1]))[:, orders]
    l2 = gram(angular, wz)
    centrifugal = l2 @ np.diag(orders * (orders + 1))
    radial = gram(phi, wy)
    mass = np.kron(gram(phi, wy * xi**2), l2) - np.kron(radial, gram(angular, wz*z**2))
    kin = 2*(np.kron(gram(dphi, wy*(xi**2-1)), l2) + np.kron(radial, centrifugal))
    potential = -4*np.kron(gram(phi, wy*xi), l2)
    lower = np.linalg.cholesky(mass)
    def normalize(operator):
        left = np.linalg.solve(lower, operator)
        normalized = np.linalg.solve(lower, left.T).T
        return (normalized + normalized.T)/2
    return normalize(kin), normalize(potential), lower


def parity_energy_force(blocks, distance):
    kin, pot, lower = blocks
    h = kin / distance**2 + pot / distance
    vals, vecs = np.linalg.eigh(h)
    state = vecs[:, 0]
    slope = state @ (-2*kin / distance**3 - pot / distance**2) @ state
    coefficients = np.linalg.solve(lower.T, state)
    return vals[0] + 1/distance, -slope + 1/distance**2, coefficients


def oriented_position(n_rad, n_ang):
    # Exact parity fold of the half-space measurement in this polynomial basis.
    y, wy = laguerre.laggauss(n_rad + 3)
    phi = laguerre.lagvander(y, n_rad - 1)
    z, wz = legendre.leggauss(2*n_ang + 5)
    z = (1 + z)/2
    angular = legendre.legvander(z, 2*n_ang - 1)
    even, odd = angular[:, ::2], angular[:, 1::2]
    angle = even.T @ (wz[:, None]*odd)
    angle2 = even.T @ ((wz*z*z)[:, None]*odd)
    return (np.kron(gram(phi, wy*(1+y/2)**2), angle)
            - np.kron(gram(phi, wy), angle2))


def radial_levels(blocks, n_grid, left, right, proton_mass, rotation=0):
    # Sine pseudospectral, reduced s-wave radial amplitude vanishes at walls.
    indices = np.arange(1, n_grid + 1)
    radius = left + (right-left)*indices/(n_grid+1)
    sine = np.sqrt(2/(n_grid+1))*np.sin(np.pi*np.outer(indices, indices)/(n_grid+1))
    squared_momenta = (indices*np.pi/(right-left))**2
    radial_kin = (sine*(squared_momenta/proton_mass)) @ sine.T
    kin, pot, _ = blocks
    electronic = np.linalg.eigvalsh(kin/radius[:, None, None]**2 + pot/radius[:, None, None])[:, 0]
    diagonal = electronic + 1/radius + rotation*(rotation+1)/(proton_mass*radius**2)
    eig = np.linalg.eigvalsh(radial_kin + np.diag(diagonal))
    return eig[:2]


def run():
    inputs = json.loads((HERE / "inputs.json").read_bytes())
    conversion = inputs["hartree_over_hc_in_inverse_cm"]
    spectra = []
    for n_rad, n_ang, grid, left, right in inputs["basis_checks"]:
        even = electronic_blocks(n_rad, n_ang, 0)
        levels = radial_levels(even, grid, left, right, inputs["proton_over_electron_mass"])
        spectra.append(round(float(np.diff(levels)[0]*conversion), 6))
    odd = electronic_blocks(n_rad, n_ang, 1)
    side = oriented_position(n_rad, n_ang)
    rows = []
    for distance in (2., 3., 4., 6.):
        vg, fg, ground = parity_energy_force(even, distance)
        vu, fu, ungerade = parity_energy_force(odd, distance)
        hopping = (vu-vg)/2
        contrast = abs(ground @ side @ ungerade)
        assert 0 < contrast < 1
        rows.append({"distance_a0": distance, "ground_total_hartree": round(float(vg), 9),
                     "odd_total_hartree": round(float(vu), 9), "hopping_hartree": round(float(hopping), 9),
                     "ground_force_au": round(float(fg), 9), "odd_force_au": round(float(fu), 9),
                     "log_hopping_slope_inverse_a0": round(float((fu-fg)/(2*hopping)), 8),
                     "first_transfer_time_atomic": round(float(np.pi/(2*hopping)), 7),
                     "max_half_space_probability": round(float((1+contrast)/2), 8)})
        step = 1e-4
        def split(r):
            return (parity_energy_force(odd, r)[0]-parity_energy_force(even, r)[0])/2
        assert abs((split(distance+step)-split(distance-step))/(2*step) + (fu-fg)/2) < 2e-8
    measured = inputs["comparison"]["fundamental_N0_cm_inverse"]
    return {"fixed_center_results": rows, "convergence_fundamental_cm_inverse": spectra,
            "prediction_minus_observed_cm_inverse": round(spectra[-1]-measured, 6),
            "relative_difference_ppm": round((spectra[-1]/measured-1)*1e6, 3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    out = run()
    if parser.parse_args().check:
        assert out == json.loads((HERE / "results.json").read_bytes())
        print("3176 Coulomb bridge forces and independent molecular vibration checked")
    else:
        print(json.dumps(out, indent=2))
