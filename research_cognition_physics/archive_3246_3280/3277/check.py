"""Transverse current kernel of the half-filled Wilson sea in unit link phases."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(relative):
    return json.loads((HERE / relative).read_text(encoding="utf-8"))


CFG = read("inputs.json")
T, R = read(CFG["band_fit"])["calibrated_hopping_and_wilson"]
MASS = read(CFG["band_inputs"])["mass_rest_gap_half"]
POLE = read(CFG["collective_spectrum"])["integration_orders"]["48"]["qz_in_pi"]["0.0"]
OMEGA = POLE["omega"] / 2


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def unit_band(k):
    d = [T * np.sin(p) for p in k] + [MASS + R * sum(1 - np.cos(p) for p in k)]
    energy = np.sqrt(dot(d, d))
    return energy, [v / energy for v in d]


class Grid:
    def __init__(self, size):
        axis = 2 * np.pi * np.arange(size) / size
        self.k = np.meshgrid(axis, axis, axis, indexing="ij", sparse=True)
        self.v = []
        self.w = []
        for i, p in enumerate(self.k):
            v, w = [0.] * 4, [0.] * 4
            v[i], v[3] = T * np.cos(p), R * np.sin(p)
            w[i], w[3] = -T * np.sin(p), R * np.cos(p)
            self.v.append(v)
            self.w.append(w)
        self.energy, self.n = unit_band(self.k)
        self.dia = -2 * np.mean(dot(self.n, self.w[0]))

    def stiffness(self):
        # Analytic second Taylor coefficient in q_z from n(k +/- q/2).
        e, n = self.energy, self.n
        vx, vz, wz = self.v[0], self.v[2], self.w[2]
        ez = dot(n, vz)
        nz = [(v - u*ez)/e for v, u in zip(vz, n)]
        ezz = dot(nz, vz) + dot(n, wz)
        nzz = [(w - u*ezz - 2*du*ez)/e for w, u, du in zip(wz, n, nz)]
        p, dp, ddp = dot(vx, n), dot(vx, nz), dot(vx, nzz)
        vv = dot(vx, vx)
        f0 = 2 * (vv - p*p)
        f2 = -2 * (vv * dot(nz, nz) + p*ddp - dp*dp)
        magnetic = np.mean(f0*ezz/(2*e*e) - f2/e) / 4
        electric = np.mean(f0/(4*e**3))
        return electric, magnetic

    def channels(self, q):
        ep, plus = unit_band([k + qi/2 for k, qi in zip(self.k, q)])
        em, minus = unit_band([k - qi/2 for k, qi in zip(self.k, q)])
        return ep + em, plus, minus, dot(plus, minus)

    def axial(self, q):
        gap, plus, minus, cosine = self.channels([0, 0, q])
        v = self.v[0]
        weight = dot(v, v) * (1 + cosine) - 2 * dot(v, plus) * dot(v, minus)
        return 2 * gap * weight, gap**2

    def axial_response(self, q, s):
        numerator, squared_gap = self.axial(q)
        denominator = squared_gap - s
        return self.dia - np.mean(numerator/denominator), np.mean(numerator/denominator**2)

    def ward(self, q):
        qhat = 2 * np.sin(np.array(q)/2)
        norm2 = qhat @ qhat
        gap, plus, minus, cosine = self.channels(q)
        vp = [dot(v, plus) for v in self.v]
        vm = [dot(v, minus) for v in self.v]
        def tensor(s):
            kernel = self.dia * np.eye(3)
            propagator = 2 * gap / (gap**2 - s)
            for i in range(3):
                for j in range(3):
                    f = dot(self.v[i], self.v[j]) * (1 + cosine) - vp[i]*vm[j] - vp[j]*vm[i]
                    kernel[i,j] -= np.mean(propagator * f)
            return kernel
        ks = tensor(0.)
        s = OMEGA**2
        density = np.mean(2*gap * (1 - cosine) / (gap**2 - s))
        dynamic = qhat @ tensor(s) @ qhat + s*density
        assert np.linalg.norm(ks @ qhat) < 1e-9 and abs(dynamic) < 1e-9
        vals = np.linalg.eigvalsh(ks)
        assert abs(vals[0]) < 1e-9 and vals[1] > 0
        return {"static_transverse_eigenvalues_over_qhat_squared": (vals[1:] / norm2).tolist(),
                "static_and_dynamic_Ward_pass": True}

    def axial_target(self, extra_electric=0., extra_magnetic=0.):
        s = OMEGA**2
        def shell(q):
            value, slope = self.axial_response(q, s)
            return (value + extra_magnetic * (2*np.sin(q/2))**2 - extra_electric*s,
                    slope + extra_electric)
        lo, hi = CFG["target_axial_q_bracket"] if extra_electric == extra_magnetic == 0 else [0., .7]
        assert shell(lo)[0] < 0 < shell(hi)[0]
        for _ in range(29):
            mid = (lo + hi)/2
            if shell(mid)[0] > 0:
                hi = mid
            else:
                lo = mid
        q = (lo + hi)/2
        root, slope = shell(q)
        assert abs(root) < 1e-9 and slope > 0
        return {"q_at_half_neutral_frequency": q, "minus_dK_ds": slope,
                "N_times_one_photon_link_weight": 1/(2*OMEGA*slope)}


def calculate():
    convergence = {}
    for size in CFG["mesh_sizes"]:
        grid = Grid(size)
        e, b = grid.stiffness()
        mass_error = grid.axial_response(0., 0.)[0]
        convergence[str(size)] = {"electric": e, "magnetic": b, "diamagnetic_contact": grid.dia,
                                  "static_uniform_cancellation_below_1e-9": bool(abs(mass_error) < 1e-9)}
    assert abs(mass_error) < 1e-10 and e > 0 and b > 0
    np.testing.assert_allclose([e,b],[convergence["64"]["electric"],convergence["64"]["magnetic"]],rtol=1e-6)
    axial = {str(q): grid.axial_response(q, 0.)[0]/(2*np.sin(q/2))**2
             for q in CFG["static_axial_q"]}
    np.testing.assert_allclose(axial["0.02"], b, rtol=.0002)
    ward = {str(q): grid.ward(q) for q in CFG["ward_momenta"]}
    controls = {}
    for extra_e, extra_b in CFG["bare_per_flavor_controls"]:
        controls[f"E={extra_e},B={extra_b}"] = grid.axial_target(extra_e, extra_b)
    selected = controls["E=0,B=0"]
    q = selected["q_at_half_neutral_frequency"]
    s = OMEGA**2
    step = .0001
    dk = (grid.axial_response(q+step,s)[0] - grid.axial_response(q-step,s)[0]) / (2*step)
    vg = dk/(2*OMEGA*selected["minus_dK_ds"])
    # Only the charged-matter triangle is reused. Its two external frequencies
    # are the same; supply the measured-on-this-saddle spatial momentum.
    charged_loop = run_path(str(HERE / CFG["matter_triangle_code"]))
    assert abs(charged_loop["W"] - OMEGA) < 1e-12
    axial_vertex = charged_loop["MaterialGrid"](96).kernel(np.array([0., 0., 1.]), 2*np.sin(q/2))
    two_mode = axial_vertex * np.sqrt(POLE["aux_one_quantum_weight_times_N"]) * selected["N_times_one_photon_link_weight"]
    return {"convergence": convergence, "soft_speed": np.sqrt(b/e),
            "soft_A_propagator_s_numerator_times_N": 1/e,
            "axial_static_K_over_qhat_squared": axial, "ward_checks": ward,
            "photon_frequency_for_axial_holdout": OMEGA, "axial_shells": controls,
            "axial_group_velocity_at_holdout": vg,
            "induced_shell_K_xy": axial_vertex, "abs_M_xy_times_sqrt_NV": abs(two_mode),
            "compact_Haar_dimer_one_unit_time_scalar":
                {str(n): np.exp(n * np.log(np.cosh(1/n))) for n in CFG["haar_dimer_time_steps"]}}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k,v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return float(f"{value:.10g}") if isinstance(value, (float, np.floating)) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = clean(calculate())
    if args.check:
        assert data == read("results.json")
        print("3277 induced gauge kernel check passed")
    else:
        (HERE / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
