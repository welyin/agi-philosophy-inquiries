"""Eight-coordinate stiffness, an energy-matched preparation, and work statistics."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RESULT = HERE / "independent_results.json"


def frame(side, k, h, kappa):
    points = side * np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 1)]
    rows = []
    for i, j in pairs:
        direction = points[j] - points[i]
        direction /= np.linalg.norm(direction)
        row = np.zeros_like(points)
        row[j], row[i] = direction, -direction
        rows.append(row.ravel())
    rows = np.array(rows)
    horizontal = (rows[0] + rows[2]) / 2
    diagonal = rows[4] - rows[5]
    stiffness = rows.T @ np.diag([k] * 4 + [h] * 2) @ rows
    stiffness += kappa * np.outer(diagonal, diagonal)
    return points, pairs, stiffness, horizontal, diagonal, rows[4]


def accessible(stiffness):
    values, vectors = np.linalg.eigh(stiffness)
    positive = values > 1e-9
    assert positive.sum() == 5
    return values[positive], vectors[:, positive]


def covariance(stiffness):
    values, vectors = accessible(stiffness)
    return (vectors / values) @ vectors.T


def pulse(stiffness, drive, read, t, mass, force):
    values, vectors = accessible(stiffness)
    phase = np.sqrt(values / mass) * t
    return float(force * ((read @ vectors) * (2*np.sin(phase/2)**2 / values)) @ (vectors.T @ drive))


def actual_lengths(points, pairs, k, h, kappa, mass, force, time, steps):
    """Velocity Verlet with both diagonal labels preserved; start from rest."""
    pos, vel = points.copy(), np.zeros_like(points)
    a, b = np.array(pairs).T
    rest = np.linalg.norm(pos[b] - pos[a], axis=1)
    weights = np.array([k] * 4 + [h] * 2)
    def step_force(p):
        diff = p[b] - p[a]
        length = np.linalg.norm(diff, axis=1)
        ext = length-rest
        tension = weights * ext
        tension[4] += kappa*(ext[4]-ext[5])-force
        tension[5] -= kappa*(ext[4]-ext[5])
        load = tension[:, None] * (diff / length[:, None])
        result = np.zeros_like(pos)
        np.add.at(result, a, load)
        np.add.at(result, b, -load)
        return result/mass
    dt = time/steps
    accel = step_force(pos)
    for _ in range(steps):
        pos += dt*vel + .5*dt**2*accel
        nxt = step_force(pos)
        vel += .5*dt*(accel+nxt)
        accel = nxt
    lengths = np.linalg.norm(pos[b]-pos[a], axis=1)
    return float(lengths[4] - lengths[5])


Q_NODES, Q_WEIGHTS = np.polynomial.legendre.leggauss(32)


def ratio_coverage(n, rel):
    """P(1-rel <= F(n,n) <= 1+rel), direct integration in log ratio."""
    lo, hi = math.log1p(-rel), math.log1p(rel)
    x = (hi+lo)/2+(hi-lo)/2*Q_NODES
    log_c = math.lgamma((n+1)/2)-math.lgamma(n/2)-math.log(2*math.sqrt(math.pi))
    density = np.exp(log_c - n*np.log1p(2*np.sinh(x/4)**2))
    return float((hi-lo)/2 * (Q_WEIGHTS @ density))


def calculate():
    spec = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    base = json.loads((HERE/spec["baseline"]).read_text(encoding="utf-8"))
    m, side = base["node_mass_kg"], base["side_m"]
    c = base["calibration"]
    k = m*c["rectangle_rad_s"]**2/2
    h = m*c["breathing_rad_s"]**2/2-k
    force = m*c["initial_width_accel_m_s2"]/2
    g = force/base["source"]["seat_travel_m"]
    time = base["holdout"]["clock_s"]
    thermal = spec["boltzmann_J_per_K"]*spec["bath_temperature_K"]
    target = spec["observed_work_ratio"]
    def assess(kappa):
        _, _, matrix, x, d, _ = frame(side, k, h, kappa)
        cov = covariance(matrix)
        return (d @ cov @ d)/(x @ cov @ x)
    low, high = 0., 10.
    assert assess(high) < target < assess(low)
    for _ in range(55):
        mid = (low+high)/2
        if assess(mid)>target:
            low = mid
        else:
            high = mid
    fitted = (low+high)/2
    points, pairs, a, x, d, drive = frame(side, k, h, fitted)
    other_kappa = spec["comparison_kappa_N_per_m"]
    _, _, b, _, _, _ = frame(side, k, h, other_kappa)
    a_cov, b_cov = covariance(a), covariance(b)
    chi_x, chi_d = float(x @ a_cov @ x), float(d @ a_cov @ d)
    warm = chi_d/(d @ b_cov @ d)
    cool = 1 - (warm-1)/2
    assert cool > 0

    # E doublet: orthogonal to the horizontal/vertical boundary strains and D.
    # Construct its projector without choosing eigenvectors inside a degeneracy.
    _, vectors = accessible(b)
    y = np.zeros((4,2))
    y[:,1] = [-.5,-.5,.5,.5]
    h_proj = np.outer(x,x) + np.outer(y.ravel(),y.ravel())
    d_proj = np.outer(d,d)/(d@d)
    hidden_proj = vectors@vectors.T - h_proj - d_proj
    assert np.allclose(hidden_proj@hidden_proj, hidden_proj) and abs(np.trace(hidden_proj)-2)<1e-12
    temps_matrix = h_proj + warm*d_proj + cool*hidden_proj
    assert np.allclose(temps_matrix@b, b@temps_matrix)
    temperatures = np.array([1.,1.,warm,cool,cool])
    nonthermal = temps_matrix@b_cov
    assert np.allclose([x @ nonthermal @ x, d @ nonthermal @ d, x @ nonthermal @ d],
                       [chi_x, chi_d, 0.], atol=1e-13, rtol=1e-11)
    assert abs(temperatures.sum()-5)<1e-12
    ruler = base["holdout"]["differential_ruler_halfwidth_m"]
    regimes = {}
    for name, matr, kk in [("common_temperature", a, fitted), ("mode_temperatures", b, other_kappa)]:
        exact = actual_lengths(points, pairs, k, h, kk, m, force, time, 2048)
        coarse = actual_lengths(points, pairs, k, h, kk, m, force, time, 1024)
        assert abs(exact-coarse)<4e-10
        regimes[name] = {
            "kappa_N_per_m": float(kk), "static_K_D_N_per_m": float(1/(d @ covariance(matr) @ d)),
            "pulse_D_linear_um": 1e6*pulse(matr, drive, d, time, m, force),
            "pulse_D_finite_lengths_um": 1e6*exact,
            "step_halving_um": 1e6*abs(exact-coarse),
        }

    width = spec["ratio_halfwidth"]/target
    low, high = 100, 300000
    while high-low>1:
        mid = (low+high)//2
        if ratio_coverage(mid, width) >= .95:
            high = mid
        else:
            low = mid
    return {
        "model": "3670 eight planar coordinates; internally prepared comparison",
        "mass_kg":m, "k_h_force_and_test_spring_SI":[k,h,force,g],
        "chi_X_D_m_per_N":[chi_x,chi_d],
        "rms_X_D_pm":[math.sqrt(thermal*z)*1e12 for z in (chi_x,chi_d)],
        "mean_spring_work_X_D_J":[g*thermal*z/2 for z in (chi_x,chi_d)],
        "work_ratio":chi_d/chi_x,
        "old_ruler_over_rms_D":ruler/math.sqrt(thermal*chi_d),
        "regimes":regimes,
        "mode_temperature_ratios":{"two_horizontal":1., "one_shear":float(warm), "two_dark":float(cool)},
        "rms_D_velocity_pm_per_s":[math.sqrt(thermal*(d @ d)*factor/m)*1e12 for factor in (1.,warm)],
        "canonical_and_comparison_mean_energy_over_kBT":[5.,float(temperatures.sum())],
        "canonical_and_comparison_total_energy_variance_over_kBT_squared":[5.,float(temperatures@temperatures)],
        "fixed_total_energy_shell":{"harmonic_modes":5,"energy_over_kBT":5.,
            "work_second_moment_over_mean_squared":2.5,"canonical_comparison":3.},
        "independent_canonical_shots_per_port":{"relative_window":width,"target_coverage":.95,
            "least_integer":high,"coverage_previous":ratio_coverage(low,width),"coverage_at_least_integer":ratio_coverage(high,width)}
    }


def agree(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agree(a[key],b[key]) for key in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(agree(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-26)
    return a==b


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    report = calculate()
    if args.check:
        if not agree(report,json.loads(RESULT.read_text(encoding="utf-8"))):
            raise SystemExit("3670 independent result differs")
        print("3670 independent check passed")
    else:
        RESULT.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
