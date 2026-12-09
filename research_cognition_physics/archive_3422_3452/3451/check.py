"""Two-mass time-of-flight inversion and the paired sea's independent phase pole."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads((BASE / path).read_text(encoding="utf-8"))


def zero(func, a, b, steps=51):
    fa, fb = func(a), func(b)
    assert fa * fb < 0
    for _ in range(steps):
        mid = (a + b) / 2
        fm = func(mid)
        if fm == 0:
            return mid
        if fa * fm > 0:
            a, fa = mid, fm
        else:
            b = mid
    return (a + b) / 2


class Sea:
    def __init__(self, n, material):
        self.masses = sorted(material["masses"])
        self.c = math.cos(material["angle"])
        self.s = math.sin(material["angle"])
        k = np.pi * ((np.arange(n) + 0.5) / n - 0.5)
        self.kz = k[None, None, :]
        f2 = self.f(k)**2
        self.xy = f2[:, None, None] + f2[None, :, None]
        self.z = self.f(self.kz)**2
        self.v2 = self.df(self.kz)**2

    def f(self, p):
        return 2 * (self.c * np.sin(p) - self.s * np.sin(3*p))

    def df(self, p):
        return 2 * (self.c * np.cos(p) - 3*self.s * np.cos(3*p))

    def gap(self, lam, g):
        bands = [m*m + self.xy + lam**2*self.z for m in self.masses]
        return zero(lambda x: sum(np.mean((b+x)**-0.5) for b in bands) - 1/g, 0., 2.)

    def uniform(self, clock, strain, g, chi, cfg):
        ell = 1 + strain
        lam = math.exp(-chi*strain)
        x = self.gap(lam, g)
        bands = [m*m + self.xy + lam**2*self.z + x for m in self.masses]
        a = sum(np.mean(b**-1.5) for b in bands)
        j = sum(np.mean(self.v2 * b**-1.5) for b in bands)
        xp = 2*chi*lam**2*sum(np.mean(self.z*b**-1.5) for b in bands)/a
        common = -1.5*(xp-2*chi*lam**2*self.z)
        ja = sum(np.mean(common*self.v2*b**-2.5) for b in bands)
        aa = sum(np.mean(common*b**-2.5) for b in bands)
        local_index_sound = lam*math.sqrt(j/a)
        phase = clock*ell*local_index_sound
        rows = []
        for p in [*cfg["fitted_phase_advances"], cfg["withheld_phase_advance"]]:
            energies = [math.sqrt(m*m+x+(lam*self.f(p))**2) for m in self.masses]
            velocities = [clock*ell*lam**2*self.f(p)*self.df(p)/e for e in energies]
            rows.append({"p": p, "frequencies": [clock*e for e in energies],
                         "velocities": velocities, "flight_times": [cfg["external_baseline"]/v for v in velocities]})
        q = 2*np.pi/cfg["phase_carrier_wavelength_in_layers"]
        h = cfg["phase_group_derivative_step"]
        omega = self.phase_pole(q, x, lam, g)
        small_q_phase_speed = clock*ell*self.phase_pole(q/8,x,lam,g)/(q/8)
        assert abs(small_q_phase_speed-phase) < 3e-6
        def slope(step):
            return (self.phase_pole(q+step,x,lam,g)-self.phase_pole(q-step,x,lam,g))/(2*step)
        group, group_half = slope(h), slope(h/2)
        extrapolated = (4*group_half-group)/3
        assert abs(group_half-group) < 1e-6
        group_lab = clock*ell*extrapolated
        return dict(clock=clock, pitch=ell, lambda_z=lam, gap_squared=x, gap_squared_derivative=xp,
                    rest_frequencies=[clock*math.sqrt(m*m+x) for m in self.masses],
                    massive=rows, quasi_characteristic_speed=clock*ell*lam*self.df(0.),
                    log_characteristic_strain_derivative=1/ell-chi,
                    phase_hydrodynamic_speed=phase, phase_spatial_stiffness=x*lam**2*j/2,
                    phase_temporal_inertia=x*a/2, uniform_compressibility_per_copy=2*x*a,
                    log_phase_speed_strain_derivative=1/ell-chi+(ja/j-aa/a)/2,
                    phase_finite_q=dict(q=q, frequency=clock*omega, phase_speed=clock*ell*omega/q,
                                        group_speed=group_lab, flight_time=cfg["external_baseline"]/group_lab,
                                        eighth_q_phase_speed=small_q_phase_speed,
                                        leading_density_pole_weight_per_site_copy=(2*x*a)*local_index_sound*q/2,
                                        two_fermion_threshold_lower_bound=2*clock*math.sqrt(self.masses[0]**2+x),
                                        group_derivative_discretization=clock*ell*abs(group-group_half)),
                    phase_speed_with_extra_density_coupling=phase*math.sqrt(1+cfg["density_interaction_counterexample"]*2*x*a))

    def phase_pole(self, q, x, lam, g):
        plus, minus = (lam*self.f(self.kz+sign*q/2) for sign in (1,-1))
        weights, sums2 = [], []
        for m in self.masses:
            common = m*m + self.xy + x
            ep, em = np.sqrt(common+plus**2), np.sqrt(common+minus**2)
            total = ep+em
            weights.append(total*(1+(common+plus*minus)/(ep*em)))
            sums2.append(total**2)
        def inverse(omega):
            return 1/g - sum(np.mean(w/(b-omega**2)) for w,b in zip(weights,sums2))
        return zero(inverse, 0., math.sqrt(self.masses[0]**2+x))


def invert(sea, state, ev, er):
    bands = state["massive"][:2]
    gap_mass2 = sea.masses[1]**2-sea.masses[0]**2
    y_bounds = []
    for row in bands:
        vl, vh = row["velocities"]
        ratio = ((vl*(1-ev)/(vh*(1+ev)))**2, (vl*(1+ev)/(vh*(1-ev)))**2)
        assert ratio[0] > 1
        y_bounds.append([gap_mass2/(r-1)-sea.masses[0]**2 for r in reversed(ratio)])
    f1, f2 = [sea.f(row["p"]) for row in bands]
    y1, y2 = y_bounds
    lam2 = [(y2[i]-y1[1-i])/(f2*f2-f1*f1) for i in (0,1)]
    x = [y1[i]-lam2[1-i]*f1**2 for i in (0,1)]
    n_ell = [bands[0]["velocities"][0]*(1+sign*ev)*math.sqrt(sea.masses[0]**2+y1[i]) /
             (lam2[1-i]*f1*sea.df(bands[0]["p"])) for i,sign in enumerate((-1,1))]
    el, eh = state["rest_frequencies"]
    clock = [math.sqrt(((eh*(1+sign*er))**2-(el*(1-sign*er))**2)/gap_mass2) for sign in (-1,1)]
    pitch = [n_ell[i]/clock[1-i] for i in (0,1)]
    return dict(y=y_bounds, lambda_z=[math.sqrt(a) for a in lam2], gap_squared=x, clock_times_pitch=n_ell,
                clock=clock, pitch=pitch)


def run(cfg):
    material = read(cfg["material"])[-1]["root"]
    gc = read(cfg["critical_exchange_calibration"])["grids"][-1]["G_c"]
    g = gc*cfg["g_over_unstrained_gc"]
    runs = []
    for mesh in cfg["meshes"]:
        sea = Sea(mesh,material)
        state = {key:sea.uniform(**cfg[key],g=g,chi=cfg["chi"],cfg=cfg) for key in ("reference","loaded")}
        r, s = state["reference"], state["loaded"]
        ideal = invert(sea,s,0.,0.)
        uncertain = invert(sea,s,cfg["fractional_velocity_half_width"],cfg["fractional_rest_frequency_half_width"])
        for key in ("pitch","clock","gap_squared","lambda_z"):
            assert abs(ideal[key][0]-s[key]) < 3e-12
            assert uncertain[key][0] < s[key] < uncertain[key][1]
        assert uncertain["pitch"][0] > 1 and uncertain["lambda_z"][1] < 1
        qp = (s["quasi_characteristic_speed"]/(s["clock"]*r["quasi_characteristic_speed"]))**2
        phase = (s["phase_hydrodynamic_speed"]/(s["clock"]*r["phase_hydrodynamic_speed"]))**2
        p = cfg["withheld_phase_advance"]
        lam, x, length_time = [ideal[k][0] for k in ("lambda_z","gap_squared","clock_times_pitch")]
        fitted_flight_times = [cfg["external_baseline"]*math.sqrt(m*m+x+(lam*sea.f(p))**2) /
                               (length_time*lam**2*sea.f(p)*sea.df(p)) for m in sea.masses]
        assert np.allclose(fitted_flight_times,s["massive"][2]["flight_times"],rtol=1e-13)
        null_sound = length_time*lam*r["phase_hydrodynamic_speed"]
        phase_test = dict(massive_only_null_sound=null_sound, sea_sound=s["phase_hydrodynamic_speed"],
                          long_wave_delay_excess=cfg["external_baseline"]*(1/s["phase_hydrodynamic_speed"]-1/null_sound))
        runs.append(dict(mesh=mesh,states=state,ideal_inversion=ideal,conditional_error_box=uncertain,
                         withheld_massive_flight_times_from_inversion=fitted_flight_times,
                         normalized_spatial_factors=dict(massive=qp,phase=phase,phase_over_massive=phase/qp),
                         independent_phase_test=phase_test))
    return dict(masses=sorted(material["masses"]),angle=material["angle"],fixed_g=g,meshes=runs)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b): compare(v,w)
    else:
        assert math.isclose(a,b,rel_tol=3e-8,abs_tol=3e-10),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    results=run(read("inputs.json"))
    if args.check:
        compare(results,read("results.json"))
        print("PASS 3451")
    else:
        (BASE/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
