"""Integer pump, differential response and drive accuracy of the registered Wilson sea."""
from pathlib import Path
from math import comb, copysign, cos, pi, sin, sqrt
import argparse
import json

import numpy as np


HERE = Path(__file__).resolve().parent


def gap_and_degree(mass, wilson, amplitude, quadrature):
    """The minimum over k lies at a corner since t >= r in this material."""
    gaps = []
    degree = 0
    for j in range(4):
        center = mass - amplitude + 2 * wilson * j
        candidates = [-1., 1.]
        if amplitude ** 2 > quadrature ** 2:
            u = -amplitude * center / (amplitude ** 2 - quadrature ** 2)
            candidates.append(float(np.clip(u, -1., 1.)))
        gaps.extend(sqrt(quadrature**2 * (1-u*u) + (center+amplitude*u)**2)
                    for u in candidates)
        if abs(center) < amplitude:
            degree += (-1)**j * comb(3, j)
    if min(gaps) < 1.e-10 or quadrature == 0:
        raise ValueError("degree requested at a potentially gapless loop")
    return min(gaps), int(copysign(1, quadrature)) * degree


class ThreeTorus:
    def __init__(self, count, mass, hopping, wilson):
        c = np.cos(np.arange(count) * (2*pi/count))
        x, y, z = c[:, None, None], c[None, :, None], c[None, None, :]
        self.cosines = x*y*z
        self.wilson_derivatives = (1-x*x)*y*z + x*(1-y*y)*z + x*y*(1-z*z)
        self.scalar = mass + wilson*(3 - x-y-z)
        self.p_square = hopping**2*(3 - x*x-y*y-z*z)
        self.hopping = hopping
        self.wilson = wilson

    def charge_density(self, phi, amplitude, quadrature):
        """Charge in units q per unit oriented flux per unit drive angle."""
        c = cos(phi)
        center = self.scalar - amplitude
        energy2 = self.p_square + (quadrature*sin(phi))**2 + (center+amplitude*c)**2
        determinant = self.hopping**3 * quadrature * (
            self.cosines*(center*c+amplitude) - self.wilson*c*self.wilson_derivatives)
        return 3*pi*float(np.mean(determinant / (energy2**2*np.sqrt(energy2))))

    def entire_loop(self, amplitude, quadrature, phases):
        # Curvature is invariant under reflection of phi about pi.
        f = [self.charge_density(i*2*pi/phases, amplitude, quadrature)
             for i in range(phases//2+1)]
        return (f[0]+f[-1]+2*sum(f[1:-1])) * 2*pi/phases

    def open_window(self, amplitude, quadrature, stop, n):
        assert n % 2 == 0
        f = [self.charge_density(i*stop/n, amplitude, quadrature) for i in range(n+1)]
        return stop/(3*n) * (f[0]+f[-1]+4*sum(f[1:-1:2])+2*sum(f[2:-1:2]))


def verify_density_and_rotator(m, t, r):
    # Determinant formula tested independently at an off-symmetry point.
    k = np.array([.27, -.63, 1.31])
    phi, a, b = .713, .31, .19
    d = np.r_[t*np.sin(k), b*sin(phi), m-a+r*sum(1-np.cos(k))+a*cos(phi)]
    derivatives = np.zeros((5, 4))
    derivatives[:3, :3] = np.diag(t*np.cos(k))
    derivatives[4, :3] = r*np.sin(k)
    derivatives[3:, 3] = [b*cos(phi), -a*sin(phi)]
    x, y, z = np.cos(k)
    expected = t**3*b*(x*y*z*((d[-1]-a*cos(phi))*cos(phi)+a)
                - r*cos(phi)*((1-x*x)*y*z+x*(1-y*y)*z+x*y*(1-z*z)))
    assert abs(np.linalg.det(np.column_stack((d, derivatives))) - expected) < 1e-12
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.diag([1, -1])
    assert np.allclose(np.linalg.multi_dot([*(np.kron(sx, s) for s in (sx, sy, sz)),
                      -np.kron(sy, np.eye(2)), np.kron(sz, np.eye(2))]), np.eye(4))


def rounded(obj):
    if isinstance(obj, dict):
        return {key: rounded(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [rounded(value) for value in obj]
    return round(obj, 9) if isinstance(obj, float) else obj


def calculate(data):
    m = json.loads((HERE/data["previous_inputs"]).read_text(encoding="utf-8"))[
        "mass_rest_gap_half"]
    t, r = json.loads((HERE/data["previous_results"]).read_text(encoding="utf-8"))[
        "calibrated_hopping_and_wilson"]
    assert t >= r > 0
    verify_density_and_rotator(m, t, r)
    amplitudes = [m if a == "m" else a for a in data["circle_scalar_amplitudes"]]
    analytic = [gap_and_degree(m, r, a, a) for a in amplitudes]
    output = {"mass_t_r": [m, t, r], "critical_amplitudes": [(m+2*j*r)/2 for j in range(4)],
              "circles": [{"A": a, "min_half_gap": e, "C2": degree}
                          for a, (e, degree) in zip(amplitudes, analytic)],
              "grids": {}, "centered_profiles": {}}
    s = data["cap_angle_in_pi"] * pi
    for n in data["momentum_grids"]:
        torus = ThreeTorus(n, m, t, r)
        output["grids"][str(n)] = [torus.entire_loop(a, a, data["phase_grid"])
                                   for a in amplitudes]
        for name, scale in data["local_profiles"]:
            gap, degree = gap_and_degree(m, r, m, scale*m)
            profile = output["centered_profiles"].setdefault(
                name, {"min_half_gap": gap, "C2": degree, "grid": {}})
            profile["grid"][str(n)] = {
                "charge_per_radian_at_zero": torus.charge_density(0, m, scale*m),
                "charge_open_window": torus.open_window(m, scale*m, s, data["cap_simpson_steps"]),
                "integral": (output["grids"][str(n)][1] if scale == 1 else
                             torus.entire_loop(m, scale*m, data["phase_grid"]))}
    assert [d for _, d in analytic] == [0, 1, -2, 1, 0]
    finest = str(max(data["momentum_grids"]))
    assert max(abs(x - d) for x, (_, d) in zip(output["grids"][finest], analytic)) < 8e-5
    s0 = output["centered_profiles"]["circle"]["grid"][finest]["charge_per_radian_at_zero"]
    s1 = output["centered_profiles"]["ellipse"]["grid"][finest]["charge_per_radian_at_zero"]
    assert abs(s0-2*s1) < 2e-12
    rate = data["slow_rate_over_m"]*m
    amp_bound = rate*(m/(2*m*m)+2*pi*(m/(4*m*m)+9*m*m/(8*m**3)))
    omega = data["laboratory_rate_over_m"]*m
    energy = sqrt(m*m+(omega/2)**2)
    output["rates"] = {
        "uniform_single_state_amplitude_bound_slow": amp_bound,
        "uniform_single_state_leakage_bound_slow": min(1., amp_bound**2),
        "k0_lab_leakage": [(omega/(2*energy)*sin(energy*pi*x/omega))**2
                            for x in data["laboratory_angles_in_pi"]],
        "max_cut_current_norm_in_units_charge_per_bond": 2*max(t,r)}
    return rounded(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    target = HERE/"results.json"
    if args.check:
        assert result == json.loads(target.read_text(encoding="utf-8")), "saved results differ"
        print("3269 main results verified")
    else:
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
