"""Lower bound using a restricted part of the two-real-photon collision integral."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def gauss(points, a, b):
    x, weights = np.polynomial.legendre.leggauss(points)
    return a + (x + 1) * (b - a) / 2, weights * (b - a) / 2


def reaction_density_over_T4(m_over_T, alpha, energy, angle, points):
    """Empty-state tree kernel on the shell, counting a photon pair only once."""
    x, wx = gauss(points, *energy)
    mu, wmu = gauss(points, *angle)
    wph = wx * x**2 / (math.pi**2 * np.expm1(x))
    s = 2 * x[:, None, None] * x[None, :, None] * (1 - mu)
    beta = np.sqrt(1 - 4 * m_over_T**2 / s)
    logratio = np.log1p(beta) - np.log1p(-beta)
    sigma = 2 * math.pi * alpha**2 / s * (
        (3 - beta**4) * logratio - 2 * beta * (2 - beta**2))
    return 0.25 * np.einsum("i,j,k,ijk->", wph, wph, wmu * (1-mu), sigma)


def closed_cell_equilibrium(masses, start, copies):
    # Equilibrium comparison at the same physical volume, with number changing.
    p, w = gauss(160, 0, 70)
    photon = math.pi**2 / 15
    def thermal_energy(T):
        rho_over_T4 = photon
        for m in masses:
            e = np.hypot(p, m/T)
            rho_over_T4 += 4 * copies * np.dot(w, p**2*e / (np.exp(e)+1)) / (2*math.pi**2)
        return T**4 * rho_over_T4
    target = photon * start**4
    low, high = 1., start
    assert thermal_energy(low) < target < thermal_energy(high)
    for _ in range(65):
        mid = (low + high)/2
        if thermal_energy(mid) > target:
            high = mid
        else:
            low = mid
    T = (low+high)/2
    assert math.isclose(thermal_energy(T), target, rel_tol=1e-12)
    return T


def calculate():
    cfg = read(HERE/"inputs.json")
    old = read(HERE/cfg["previous_inputs"])
    masses = np.array(old["relative_masses"]) * old["reference_electron_mass_MeV"]
    alpha = cfg["fine_structure"]
    a, b = energy = cfg["photon_energy_over_T"]
    mu0, mu1 = angle = cfg["photon_angle_cosine"]
    tmin, tmax = cfg["temperature_window_MeV"]
    s_lo, s_hi = 2*a*a*(1-mu1), 2*b*b*(1-mu0)
    beta_lo = math.sqrt(1 - 4 * (max(masses)/tmin)**2 / s_lo)
    sigma_lo = 4 * math.pi * alpha**2 * beta_lo / s_hi
    photon_lo = (b**3-a**3)/(3*math.pi**2*math.expm1(b))
    tree = 0.5 * photon_lo**2 * ((mu1-mu0)/2) * (1-mu1) * sigma_lo
    empty = cfg["min_relative_pair_cross_section"] * tree
    net = empty * (1-cfg["target_activity"]**2) / 4
    hcoeff = math.sqrt(8 * math.pi**3 * cfg["rho_effective_dof_upper"]/90) / cfg["planck_mass_unreduced_MeV"]
    continuum_cap = 2 / math.pi**2  # particles only, two spin states
    lower_speed = 2/math.pi  # E >= lower_speed*|p| in the whole first zone
    density_cap = continuum_cap / lower_speed**3
    hmax = hcoeff * tmax**2
    upper_n = density_cap * tmax**3
    growth = net*tmin**4 - 3*hmax*upper_n
    assert growth > 0
    duration = upper_n/growth
    kmin = empty*tmin / (4*density_cap)
    limit = kmin/(kmin+3*hmax)
    target99 = 0.99
    time99 = -math.log1p(-target99/limit)/(kmin+3*hmax)
    rows = []
    for t in [tmin, 2., tmax]:
        exact = [reaction_density_over_T4(m/t, alpha, energy, angle, 24) for m in masses]
        check = [reaction_density_over_T4(m/t, alpha, energy, angle, 40) for m in masses]
        assert all(math.isclose(x,y,rel_tol=1e-10) for x,y in zip(exact,check))
        assert min(exact) > tree
        rows.append(dict(T_MeV=t, shell_empty_tree_rate_over_T4_by_mass=exact))
    copies = old["dirac_copies_per_mass"]
    state_weight = 2 + len(masses)*copies*7/8*4
    t_start = cfg["finite_cell_initial_photon_temperature_MeV"]
    # Integrate (1+v*p/T)exp(-v*p/T) over all momenta, v=2/pi.
    rough_g = 2 + len(masses)*copies*4 * 120/(math.pi**4*lower_speed**3)
    prior = read((HERE / cfg["previous_inputs"]).parent / "results.json")
    g_ch_min = prior["temperatures"][0]["entropy_g_finite_bracket"][0] - 2
    return dict(beta_min=beta_lo, shell_photon_density_lower_over_T3=photon_lo,
                sigma_tree_lower_times_T2=sigma_lo, tree_empty_lower_over_T4=tree,
                matched_empty_lower_over_T4=empty, net_lower_over_T4_if_underoccupied=net,
                minimum_empty_rate_over_H_density=empty/(hcoeff*density_cap*tmax),
                minimum_net_rate_over_H_density=net/(hcoeff*density_cap*tmax),
                full_window_first_exit_upper_s=duration * cfg["hbar_MeV_s"],
                maximum_H_times_first_exit=hmax*duration,
                continuum_density_cap_over_T3=continuum_cap,
                full_band_density_cap_over_T3=density_cap,
                kinetic_model_lower_asymptote=limit,
                kinetic_model_time_to_activity_99_s=time99*cfg["hbar_MeV_s"],
                thermal_history_Neff_upper_at_activity_99=3*(5.5/(2+target99*g_ch_min))**(4/3),
                finite_cell_continuum_T_lower_MeV=t_start*(2/state_weight)**0.25*math.exp(-hmax*duration),
                finite_cell_whole_band_T_lower_MeV=t_start*(2/rough_g)**0.25*math.exp(-hmax*duration),
                finite_cell_final_static_T_MeV=closed_cell_equilibrium(masses,t_start,copies),
                vacuum_shell_quadratures=rows)


def compare(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-11,abs_tol=0.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate()
    if parser.parse_args().check:
        if not compare(result, read(HERE/"results.json")):
            raise SystemExit("3676 stored results differ")
        print("3676 energy, detailed balance and collision-window checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
