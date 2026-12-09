"""Number-preserving phase pulses and an independent energy witness for four finite samples."""
import argparse
import json
import math
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
KB_OVER_H = 1.380649e-23 / 6.62607015e-34


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def one_body(nx, ny, flux, original):
    sites = nx * ny
    raw = np.zeros((sites, sites), complex)
    field = 2*np.pi*flux/sites
    for y in range(ny):
        for x in range(nx):
            i = x + nx*y
            ax = -field*nx*y if x == nx-1 else 0
            raw[(x+1) % nx + nx*y, i] = -np.exp(1j*ax)
            raw[x + nx*((y+1) % ny), i] = -np.exp(1j*field*x)
    values, basis = np.linalg.eigh(raw + raw.conj().T)
    x = (values + (1+math.sqrt(3))/2)/original["single_particle_spectral_radius_about_midgap"]
    assert np.max(abs(x)) < 1
    order = original["majority_polynomial_degree"]
    k = np.arange((1+order)//2, order+1)
    logc = np.array([math.lgamma(order+1)-math.lgamma(i+1)-math.lgamma(order-i+1) for i in k])
    p = (1-abs(x))[:, None]/2
    tail = np.exp(logc + np.log(p)*k + np.log1p(-p)*(order-k)).sum(axis=1)
    flat = original["high_band_cost_V"]*np.where(x < 0, tail, 1-tail)
    return (basis*flat) @ basis.conj().T, flat


def evaluate(shape, base, original, pin, cfg):
    nx, ny, particles = shape
    sites = nx*ny
    flux = 3*particles+1
    h, eig = one_body(nx, ny, flux, original)
    u = np.arange(sites) % nx
    v = np.arange(sites) // nx
    phases = np.exp(2j*np.pi*((nx//2)*u/nx+(ny//2)*v/ny))
    kicked = phases.conj()[:, None]*h*phases
    # Averaging momentum shifts kills all single-particle off-diagonals.
    averaged = np.zeros_like(h)
    for ky in range(ny):
        for kx in range(nx):
            z = np.exp(2j*np.pi*(kx*u/nx+ky*v/ny))
            averaged += z.conj()[:, None]*h*z/sites
    assert np.max(abs(averaged-np.diag(np.diag(h)))) < 1e-10
    dose_min = np.linalg.eigvalsh(h+kicked)[:particles].sum()
    diag_min = np.sort(h.diagonal().real)[:particles].sum()
    # Trial: occupy the lowest orbitals; every occupation configuration has <=2N bonds.
    pin_u = pin["pin_amplitude_over_V"]
    scale = original["interaction_over_h_GHz"]*1e9
    trial_upper = eig[:particles].sum() + 2*particles + pin_u
    width = (original["high_band_cost_V"]+2)*particles + pin_u
    guard = cfg["hamiltonian_roundoff_guard_V"]
    results = {}
    for temperature in base["temperatures_K"]:
        initial_upper = trial_upper + KB_OVER_H/scale*temperature*math.log(math.comb(sites, particles))+guard
        fixed_lower = dose_min - 2*initial_upper - guard
        random_lower = diag_min - initial_upper - guard
        assert fixed_lower > 0 and random_lower > 0
        # Four independently estimated endpoint means; each kick may leave an imperfect final sample.
        # Randomization error in the preparation can affect both initial and final readouts.
        tv = cfg["end_state_trace_distance_tolerance"]
        systematic = 4*cfg["each_energy_abs_calibration_V"]+4*tv*width
        useful = fixed_lower-systematic
        assert useful > 0
        stat_error = useful/8
        shots = math.ceil(width**2*math.log(8/cfg["family_failure_probability"])/(2*stat_error**2))
        results[str(temperature)] = {
            "preparation_energy_upper_V":initial_upper,
            "fixed_kick_work_lower_V":fixed_lower,
            "twirl_work_preparation_lower_V":random_lower,
            "twirled_state_subsequent_ideal_kick_work_V":0.,
            "summed_endpoint_systematic_V":systematic,
            "shots_each_of_four_energy_batches":shots,
        }
    return {"flux":flux, "random_phase_settings":sites,
            "sum_lowest_eigs_h_plus_kicked_h_V":dose_min,
            "lowest_diagonal_sum_V":diag_min,
            "full_energy_range_upper_V":width,"temperatures":results}


def compare(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(compare(a, y[k]) for k,a in x.items())
    if isinstance(x, float):
        return math.isclose(x,y, rel_tol=5e-9, abs_tol=5e-10)
    return x == y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = read("independent_inputs.json")
    base, original, pin = [read(cfg[k]) for k in ("base","original","pin")]
    assert base["boundary_twists"] == [0,0] and base["pin_site"] == 0
    output = {f"{nx}x{ny}":evaluate((nx,ny,n),base,original,pin,cfg)
              for nx,ny,n in base["samples"]}
    if args.check:
        assert compare(output,read("independent_results.json"))
        print("3788 fixed-charge window invariance, prescribed kick and preparation energy bounds reproduced")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
