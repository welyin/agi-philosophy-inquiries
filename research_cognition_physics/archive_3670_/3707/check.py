"""Fixed-Gauss, fixed-winding force and absolute mixed-face spectral moments."""
import argparse
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
L = P["L"]
V = L**3
Z = P["z0"]
F0 = P["f0_Hz"]
DISP = P["displacement_over_ell"]
FORCE_UNIT = P["h_J_s"] * F0 / P["ell_m"] * 1e18
SITES = np.indices((L, L, L)).reshape(3, -1).T


def differences():
    matrices = []
    for axis in range(3):
        next_site = (SITES + np.eye(3, dtype=int)[axis]) % L
        neighbor = np.ravel_multi_index(next_site.T, (L, L, L))
        delta = -np.eye(V)
        delta[np.arange(V), neighbor] = 1
        matrices.append(delta)
    return matrices


DX, DY, DZ = differences()
ZERO = np.zeros_like(DX)
CURL = np.block([[ZERO, -DZ, DY], [DZ, ZERO, -DX], [-DY, DX, ZERO]])
RHO = np.zeros(V)
for x_site, charge in zip(P["source_sites_x"], P["source_charges_qstar"]):
    RHO[x_site*L**2] = charge
HARMONIC = np.kron(np.eye(3), np.ones((1, V)))
CONSTRAINT = np.vstack((np.hstack([-d.T for d in (DX, DY, DZ)])[:-1], HARMONIC))
FACE = (-1.)**SITES[:, 2] / np.sqrt(V)
PORTS = np.column_stack([np.r_[np.zeros(V), -FACE, np.zeros(V)]
                         + sign*np.r_[FACE, np.zeros(2*V)] for sign in (1, -1)]) / np.sqrt(2)
PORTS = CURL.T @ PORTS


def electric_operator(x, slopes, power):
    def eigenvalue(sign):
        return (Z/2 * (1 + (1 + sign*x*slopes/Z)**2))**power
    plus, minus = eigenvalue(1), eigenvalue(-1)
    diagonal = np.diag((plus+minus)/2)
    cross = np.diag((plus-minus)/2)
    return np.block([[diagonal, cross, ZERO], [cross, diagonal, ZERO],
                     [ZERO, ZERO, Z**power*np.eye(V)]])


def full_spectrum(x, slopes):
    electric_root = electric_operator(x, slopes, 0.5)
    magnetic = np.block([
        [np.eye(V)+P["lambda"]*(1+x)**2*d.T@d if i == j else ZERO
         for j in range(3)] for i, d in enumerate((DX, DY, DZ))])
    amplitude = CURL @ electric_root
    eigenvalues, vectors = np.linalg.eigh(amplitude.T @ magnetic @ amplitude / Z)
    usable = eigenvalues > 1e-9
    assert sum(usable) == 2*(V-1)
    nu = np.sqrt(eigenvalues[usable])
    weight = (vectors[:, usable].T @ (electric_root @ PORTS))**2
    occupation_factor = np.tanh(P["h_J_s"]*F0*nu/(2*P["kB_J_K"]*P["T_K"]))
    sym_peak_variances = weight / (2*nu*occupation_factor)[:, None]
    moment_peak = ((2*nu*occupation_factor)[:, None] * sym_peak_variances)/4
    moments = moment_peak.sum(axis=0)
    np.testing.assert_allclose(moments, np.sum((electric_root @ PORTS)**2, axis=0)/4)
    np.testing.assert_allclose(moments[0]-moments[1], 2*x*slopes.mean())
    bound_A = Z/2*(1+(1+abs(x)*max(abs(slopes))/Z)**2)
    bound_freq = F0*np.sqrt(12*(1+4*P["lambda"]*(1+x)**2)*bound_A/Z)
    assert max(nu)*F0 <= bound_freq*(1+1e-10)
    return {"moments_plus_minus": moments.tolist(),
            "port_variances":sym_peak_variances.sum(axis=0).tolist(),
            "moment_above_12_GHz":moment_peak[nu*F0>12e9].sum(axis=0).tolist(),
            "highest_eigenfrequency_GHz":float(max(nu)*F0/1e9),
            "sufficient_bandwidth_GHz":float(bound_freq/1e9)}


def energy_mixed_difference(x, slopes):
    inverse = electric_operator(x, slopes, -1)
    columns = []
    for tx in P["windings_x"]:
        for ty in P["windings_y"]:
            columns.append(np.r_[RHO[:-1], tx, ty, 0])
    targets = np.array(columns).T
    potentials = np.linalg.solve(CONSTRAINT @ inverse @ CONSTRAINT.T, targets)
    energies = np.sum(targets * potentials, axis=0)/2
    return energies @ np.array([1,-1,-1,1])


def calculate():
    dx = P["windings_x"][1]-P["windings_x"][0]
    dy = P["windings_y"][1]-P["windings_y"][0]
    gain = FORCE_UNIT*dx*dy/V
    error_slope = P["moment_absolute_halfwidth"]/DISP
    half = error_slope*gain + 4*P["force_per_sector_halfwidth_aN"]
    rows = []
    for eta in P["charge_capacitance_eta"]:
        slopes = P["neutral_shear_slope"] + eta*RHO**2
        negative, positive = [full_spectrum(x, slopes) for x in [-DISP, DISP]]
        nm, pm = [np.array(v["moments_plus_minus"]) for v in (negative, positive)]
        slope = ((pm[0]-pm[1])-(nm[0]-nm[1]))/(4*DISP)
        force = -gain*slope
        step = 1e-6
        central = -FORCE_UNIT*(energy_mixed_difference(step, slopes)
                               - energy_mixed_difference(-step, slopes))/(2*step)
        assert abs(central - force) < 1e-5
        rows.append({"eta":eta,"loaded_spectrum_at_minus_x":negative,
                     "loaded_spectrum_at_plus_x":positive,"loaded_slope":slope,
                     "force_aN":force,"constrained_force_check_aN":round(float(central),5),
                     "predicted_force_readout_aN":[force-half,force+half]})
    gap = rows[0]["predicted_force_readout_aN"][0]-rows[1]["predicted_force_readout_aN"][1]
    assert gap>0
    return {"cells":V,"modes":2*(V-1),"gain_aN_per_unit_slope":gain,
            "spectral_slope_halfwidth":error_slope,"readout_halfwidth_aN":half,
            "worst_case_separation_aN":gap,"rows":rows,
            "neutral_spectrum_for_both_candidates":"eta=0 row at the same displacement"}


def compare(value, saved):
    if isinstance(value, dict):
        assert value.keys() == saved.keys()
        for k in value:
            compare(value[k], saved[k])
    elif isinstance(value, str):
        assert value == saved
    else:
        np.testing.assert_allclose(value, saved, rtol=1e-8, atol=1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        saved = json.loads((HERE/"results.json").read_text(encoding="utf8"))
        for row, other in zip(result.pop("rows"), saved.pop("rows"), strict=True):
            compare(row, other)
        compare(result, saved)
        print("3707 verified: full mixed-face spectra and four charged clamp forces")
    else:
        print(json.dumps(result, indent=2))
