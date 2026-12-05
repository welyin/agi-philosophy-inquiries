"""Finite-mode Dirac stress drives the same Bianchi-I receiver experiment as 2797."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Experiment:
    def __init__(self, parent, release):
        self.c = parent["c0"]
        self.kappa = parent["calibrated_kappa_in_field_units"] / self.c
        self.n = parent["initial_pairs_per_unit_volume"]
        self.dust = parent["extra_comoving_rest_energy_density_at_initial_cut"]
        self.side = parent["torus_side_at_initial_cut"]
        self.window = parent["clock_length_window"]
        self.distance = parent["receiver_comoving_distance"]
        assert parent["cosmological_term"] == 0
        rest_factor = math.sqrt(1 - release["com_beta"]**2)
        legs = np.array([release[key] for key in
                         ("cargo_out_Y_E_cpx_cpy", "target_out_Y_E_cpx_cpy")])
        self.q = abs(legs[0, 2])
        np.testing.assert_allclose(legs[0, 2], -legs[1, 2])
        self.energy = legs[:, 0] * rest_factor
        self.rest = np.sqrt(self.energy**2 - self.q**2)
        self.rho0 = self.dust + self.n * sum(self.energy)
        self.h0 = math.sqrt(self.kappa * self.rho0 / 3)
        self.angle0 = np.arctan(self.q / self.rest)

    def finite_certificate(self):
        theta = 3*self.h0
        u, length = self.window, self.distance
        vmax = math.exp(theta*u)
        amax = math.exp(theta*u/3 + 2*self.kappa*self.n*self.q*u*u/3)
        angle_min = np.arctan(self.q / (amax*self.rest))
        min_sx = np.sin(2*angle_min-self.angle0)
        assert np.all(2*angle_min > self.angle0)
        speed_integral = -math.expm1(-theta*u)/theta
        assert speed_integral > length
        pressure = self.n*self.q*sum(min_sx)/amax
        shear_rate = self.kappa*pressure/vmax
        log_gap = shear_rate*length**2/2
        dz = math.expm1(log_gap)
        delay = math.exp(-theta*u-log_gap)*shear_rate*length**3/(6*self.c)
        delta = self.angle0-angle_min
        bound_pr = self.n*self.q*sum(2*np.sin(delta/2))
        bound_en = self.n*sum(self.energy*(1-np.cos(delta)))
        dleg = self.n*self.q**2/self.energy
        dprime_q = -4*self.h0*sum(dleg)
        dprime_c = -self.h0*np.sum(dleg*(5-(self.q/self.energy)**2))
        return {
            "rest_energies": self.rest.tolist(), "q_c_times_physical_momentum": self.q,
            "box_momentum_grid_offset_fraction": (self.q*self.side/(self.c*2*math.pi)) % 1,
            "number_of_pairs": self.side**3*self.n, "a_upper": amax, "V_upper": vmax,
            "rescaled_mode_alpha_lower_per_leg": min_sx.tolist(),
            "same_scale_energy_difference_upper": bound_en,
            "same_scale_single_axis_pressure_difference_upper": bound_pr,
            "V_Py_all_y_lower": pressure, "all_y_shear_rate_lower": shear_rate,
            "all_y_redshift_contrast_lower": dz, "all_y_clock_delay_lower": delay,
            "null_distance_until_U_lower": speed_integral,
            "initial_all_y_pressure_slope_dirac_collisionless": [dprime_q, dprime_c],
        }

    def source(self, state, fractions):
        logs = state[:3]
        volume = math.exp(sum(logs))
        k = self.q*np.exp(-logs[:2])
        spin = state[9:].reshape(2, 2, 3)
        orbital = k*spin[:, :, 0]
        energy = self.rest[:, None]*spin[:, :, 2] + orbital
        rho = (self.dust+self.n*np.dot(fractions, energy.sum(axis=0)))/volume
        pressure = np.zeros(3)
        pressure[:2] = self.n*fractions*orbital.sum(axis=0)/volume
        return k, spin, rho, pressure

    def derivative(self, state, fractions):
        k, spin, rho, pressure = self.source(state, fractions)
        dim_rate = 2/self.c
        out = np.empty_like(state)
        out[:3] = h = state[3:6]
        out[3:6] = self.kappa*((rho-sum(pressure))/2+pressure) - sum(h)*h
        out[6:9] = np.exp(-state[:3])
        ds = out[9:].reshape(2, 2, 3)
        ds[:, :, 0] = -dim_rate*self.rest[:, None]*spin[:, :, 1]
        ds[:, :, 1] = dim_rate*(self.rest[:, None]*spin[:, :, 0]-k*spin[:, :, 2])
        ds[:, :, 2] = dim_rate*k*spin[:, :, 1]
        return out

    def step(self, state, fractions, dt):
        a = self.derivative(state, fractions)
        b = self.derivative(state+dt*a/2, fractions)
        c = self.derivative(state+dt*b/2, fractions)
        d = self.derivative(state+dt*c, fractions)
        return state+dt*(a+2*b+2*c+d)/6

    def run(self, p, steps):
        fractions = np.array([1-p, p])
        spins = np.zeros((2, 2, 3))
        spins[:, :, 0] = np.sin(self.angle0)[:, None]
        spins[:, :, 2] = np.cos(self.angle0)[:, None]
        state = np.r_[np.zeros(3), np.full(3, self.h0), np.zeros(3), spins.ravel()]
        times = np.full((2, 2), np.nan)
        defect = spin_defect = 0.
        dt = self.window/steps
        for j in range(steps):
            nxt = self.step(state, fractions, dt)
            _, spin, rho, _ = self.source(nxt, fractions)
            hx, hy, hz = nxt[3:6]
            defect = max(defect, abs(hx*hy+hy*hz+hz*hx-self.kappa*rho))
            spin_defect = max(spin_defect, float(np.max(abs((spin**2).sum(axis=2)-1))))
            for axis in range(2):
                if not math.isnan(times[axis, 0]) or nxt[6+axis] < self.distance:
                    continue
                lo, hi = 0., dt
                for _ in range(40):
                    mid = (lo+hi)/2
                    if self.step(state, fractions, mid)[6+axis] < self.distance:
                        lo = mid
                    else:
                        hi = mid
                when = (hi+lo)/2
                arrival = self.step(state, fractions, when)
                times[axis] = [(j*dt+when)/self.c, math.expm1(arrival[axis])]
            state = nxt
        assert np.isfinite(times).all() and defect < 1e-10 and spin_defect < 2e-8
        return times, defect, spin_defect


def compute():
    cfg = read(HERE/"inputs.json")
    parent = read(HERE/cfg["parent_config"])
    old = read(HERE/cfg["release_results"])
    kinetic = read(HERE/cfg["collisionless_prediction"])["conditional_continuum_predictions"]
    release = next(row for row in old["trials"] if row["trial"] == parent["input_trial"])
    model = Experiment(parent, release)
    assert cfg["hbar_clock"] == 1
    cert = model.finite_certificate()
    rows = []
    for p in cfg["policies_y"]:
        coarse, _, _ = model.run(p, cfg["integration_steps"][0])
        fine, constr, norm = model.run(p, cfg["integration_steps"][1])
        discrepancy = float(np.max(abs(coarse-fine)))
        assert discrepancy < 1e-8
        delay, redshift = fine[1]-fine[0]
        kin = next(row for row in kinetic if row["p_y"] == p)
        if p == 1:
            assert delay > cert["all_y_clock_delay_lower"]
            assert redshift > cert["all_y_redshift_contrast_lower"]
        if p == 0.5:
            assert abs(delay)+abs(redshift) < 1e-12
        rows.append({"p_y": p, "axis_x_y_arrival_tau_redshift": fine.tolist(),
                     "dirac_delay": delay, "dirac_redshift_contrast": redshift,
                     "dirac_minus_collisionless_delay": delay-kin["y_minus_x_arrival"],
                     "dirac_minus_collisionless_redshift_contrast": redshift-kin["y_minus_x_redshift"],
                     "max_grid_change": discrepancy, "constraint_defect": constr,
                     "bloch_norm_squared_defect": norm})
    return {"round":2798, "analytic_certificate": cert, "numerical_same_initial_data": rows}


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for entry, previous in zip(actual, saved):
            compare(entry, previous)
    else:
        np.testing.assert_allclose(actual, saved, rtol=1e-8, atol=2e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    result = compute()
    dest = HERE/"results.json"
    if parser.parse_args().write:
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    else:
        compare(result, read(dest))
    print(json.dumps(result, ensure_ascii=False))
