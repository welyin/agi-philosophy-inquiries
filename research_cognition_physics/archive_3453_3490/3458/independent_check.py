"""A clock-tracking LC circuit and its genuine Zeeman compensation."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
OMEGA = 1.0
J = 1.0


def oscillator(n, cutoff):
    level = np.arange(cutoff)
    two = np.diag(np.sqrt(level[2:] * (level[2:] - 1)), 2)
    return OMEGA / 4 * ((1 + n*n) * np.diag(2*level+1)
                        + (n*n-1) * (two + two.T))


def pair(s, cutoff, all_sectors):
    clocks = np.sqrt([1-s, 1+s])
    ident = np.eye(cutoff)
    size = cutoff**2
    swap = np.eye(size)[np.arange(size).reshape(cutoff, cutoff).T.ravel()]
    base = (np.kron(oscillator(clocks[0], cutoff), ident)
            + np.kron(ident, oscillator(clocks[1], cutoff)))
    common = base + (J-OMEGA*clocks.sum()/2)*np.eye(size)
    cold = np.linalg.eigvalsh(common - J*swap)[0]
    if not all_sectors:
        return cold
    both = np.kron(np.eye(2), common) + np.kron(np.diag(OMEGA*clocks), np.eye(size))
    single = {}
    for key, spin_swap in (("stationary", np.eye(2)), ("carried", np.array([[0,1],[1,0]]))):
        single[key] = float(np.linalg.eigvalsh(both - J*np.kron(spin_swap, swap))[0] - cold)
    ds = 1e-4
    slope = (pair(s+ds, cutoff, False)-pair(s-ds, cutoff, False))/(2*ds)
    return {"cold_energy_both_wirings":float(cold), "fixed_budget_dE_ds":float(slope),
            "one_spin_sector_gap":single}


def transport(n):
    cells = 12
    shift = np.roll(np.eye(cells),1,axis=0)
    lap = 2*np.eye(cells)-shift-shift.T
    time = 1.0
    rows = {}
    for label, portable in (("stationary", False), ("carried", True)):
        h = OMEGA*n*np.eye(cells) + J*int(portable)*lap
        eig, vec = np.linalg.eigh(h)
        psi = vec @ (np.exp(-1j*time*eig)*vec[0])
        momentum = 2*np.pi*np.arange(cells)/cells
        direct = np.fft.ifft(np.exp(-1j*time*(OMEGA*n+J*portable*(2-2*np.cos(momentum)))))
        assert np.max(np.abs(psi-direct)) < 4e-14
        probs = abs(psi)**2
        assert abs(sum(probs)-1) < 1e-13
        rows[label] = {"probability_distance_0_1_2_on_positive_side":probs[:3].tolist(),
                       "local_pulse_mean_energy":float(h[0,0]), "time":time}
    return rows


def finite_bias(n):
    # Two equal inductors, C=1/2. The two oscillator centers differ by one flux unit.
    cutoff = 24
    coeff = np.arange(cutoff)
    lowering = np.diag(np.sqrt(coeff[1:]), 1)
    flux = (lowering+lowering.T)/math.sqrt(2)
    base = np.diag(2*coeff+1.)
    def coil(spin):
        center = (n-spin)/2
        return base - 2*center*flux + ((n+spin)**2/4+center**2)*np.eye(cutoff)
    down, u = np.linalg.eigh(coil(-1))
    up, v = np.linalg.eigh(coil(1))
    weights = abs(v.T @ u[:,0])**2
    gap = up-down[0]
    expected = [math.exp(-.5)*(.5**i)/math.factorial(i) for i in range(4)]
    assert np.max(abs(weights[:4]-expected)) < 1e-12
    assert np.max(abs(gap[:4] - n - 2*np.arange(4))) < 1e-11
    return {"finite_bias_spin_flip_lines":gap[:4].tolist(), "first_four_weights":weights[:4].tolist(),
            "mean_work":float(weights @ gap), "zero_point_plus_down_bias":float(OMEGA*n/2+down[0])}


def run():
    original = json.loads((HERE.parent/"3453"/"results.json").read_text(encoding="utf-8"))
    kappa_old = original["total_massless_gradient"]
    # y=N^2. Uniform residual energy per site (Omega-gamma)*sqrt(y)/2.
    stiffness = kappa_old + J/16
    checks = {}
    for gamma in (0., .96, 1., 1.04):
        r = (gamma-OMEGA)/8
        checks[str(gamma)] = {"local_curvature_in_y":r,
                              "longwave_crossover_length":math.sqrt(stiffness/abs(r)) if r else None}
        finite = {}
        for row in original["finite_periodic_boxes"]:
            hop = 4*J*math.sin(row["q"]/2)**2
            finite[str(row["length"])] = r + row["total_kernel"] + OMEGA*hop/(8*(2*OMEGA + hop))
        checks[str(gamma)]["axis_mode_total_curvature_by_length"] = finite
    assert checks["0.96"]["axis_mode_total_curvature_by_length"]["32"] > 0
    assert checks["0.96"]["axis_mode_total_curvature_by_length"]["64"] < 0
    coarse = pair(.36, 9, True)
    fine = pair(.36, 14, True)
    assert abs(fine["cold_energy_both_wirings"]-coarse["cold_energy_both_wirings"]) < 1e-7
    assert abs(fine["fixed_budget_dE_ds"]-coarse["fixed_budget_dE_ds"]) < 1e-6
    assert max(abs(fine["one_spin_sector_gap"][s]-coarse["one_spin_sector_gap"][s])
               for s in ("carried","stationary")) < 3e-7
    n = 1.21
    # Local spin and oscillator flips at q=pi/3; even oscillator line from an impedance ramp.
    q = math.pi/3
    disp = 2*J*(1-math.cos(q))
    return {"parameters":{"Omega":OMEGA,"J":J,"thermal_state":"cold","kappa_y_old":kappa_old,
                          "two_site_density_modulation":.36,"probe_clock":n},
            "curvature_and_width":checks,
            "two_site_Fock_cutoffs":{"9":coarse,"14":fine},
            "ring_12":transport(n),
            "one_cell_finite_compliance":finite_bias(n),
            "spectra_q_pi_over_3":{"oscillator_X_line":OMEGA*n+disp,
                "stationary_spin_line":OMEGA*n,"carried_spin_line":OMEGA*n+disp,
                "clock_modulation_even_line":2*OMEGA*n+disp,
                "static_kernel_log_clock":OMEGA*n/2*disp/(2*OMEGA*n+disp)}}


def equal(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a, (int,float)):
        return math.isclose(a,b,abs_tol=2e-9,rel_tol=2e-7)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=run()
    path=HERE/"independent_results.json"
    if args.check:
        assert equal(output,json.loads(path.read_text(encoding="utf-8")))
        print("3458 independent OK: Zeeman load, same cold energy, distinct mobile clock excitation")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
