"""Finite local spring tickle, unknown readout axes, and time-ordered Ca-ion transfer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def val(x):
    return round(float(x), 9)


def values(xs):
    return [val(x) for x in xs]


class Interval:
    def __init__(self, low, high):
        self.low, self.high = low, high

    def __add__(self, other):
        return Interval(self.low+other.low, self.high+other.high)

    def __sub__(self, other):
        return Interval(self.low-other.high, self.high-other.low)

    def square(self):
        bounds = [self.low**2, self.high**2]
        return Interval(0 if self.low*self.high <= 0 else min(bounds), max(bounds))

    def ratio(self, other):
        assert other.low > 0
        quotients = [a/b for a in [self.low,self.high] for b in [other.low,other.high]]
        return Interval(min(quotients),max(quotients))

    def pair(self):
        return values([self.low,self.high])


def static_interval(row, error_kHz, theta):
    pairs = []
    for key in ["unperturbed_kHz","local_probe_kHz"]:
        low,high = [Interval(v-error_kHz,v+error_kHz).square() for v in row[key]]
        pairs.append((high-low,high+low))
    (g,tr),(gp,trp) = pairs
    h = trp-tr
    delta = (gp.square()-g.square()-h.square()).ratio(h)
    delta = Interval(delta.low/2,delta.high/2)
    temp = g.square()-delta.square()
    assert temp.low > 0
    coef = Interval(math.sqrt(temp.low)/2,math.sqrt(temp.high)/2)
    correction = ((1-math.cos(2*theta))*coef.high +
                  math.sin(2*theta)*max(abs(delta.low),abs(delta.high))/2)
    physical = Interval(coef.low-correction,coef.high+correction)
    return {"local_tickle_kHz2":h.pair(),"signed_diagonal_difference_kHz2":delta.pair(),
            "offdiagonal_magnitude_if_aligned_kHz2":coef.pair(),
            "offdiagonal_magnitude_with_angle_kHz2":physical.pair(),
            "maximum_angle_correction_kHz2":val(correction)}, physical


def coulomb(distance, c):
    m = 40*c["u_kg_approx"]
    return 2*c["Coulomb_Nm2_C2"]*c["electron_C"]**2/(m*(distance*1e-6)**3*(2*math.pi*1000)**2)


def exposure_duration(dt, detuning, reference_Hz, g_Hz):
    # Common q,p convention. detuning is the differential rotation coefficient in units of g.
    stiffness = reference_Hz**2*np.eye(2) + 2*reference_Hz*g_Hz*np.array([[detuning,-1],[-1,-detuning]])
    frequency_squared, modes = np.linalg.eigh(stiffness)
    assert min(frequency_squared) > 0
    f = np.sqrt(frequency_squared)
    c, s = np.cos(2*np.pi*f*dt), np.sin(2*np.pi*f*dt)
    def diagonal(t):
        return (modes*t) @ modes.T
    return np.block([[diagonal(c), diagonal(reference_Hz*s/f)],
                     [-diagonal(f*s/reference_Hz),diagonal(c)]])


def mechanical(row, kHz2, ramp_us, steps, fraction):
    reference_Hz = row["reference_kHz"]*1000
    g_Hz = kHz2*1e6/(2*reference_Hz)
    angular_g = 2*np.pi*g_Hz
    detuning = row["detune_in_coupling_units"]
    total_resonant = np.pi/(2*angular_g)
    detuned_hold = np.pi/(2*angular_g*np.hypot(1,detuning))
    ramp = ramp_us*1e-6
    profile = [(fraction*total_resonant, 0)]
    alphas = [(1-np.cos(np.pi*(i+0.5)/steps))/2 for i in range(steps)]
    if ramp:
        profile.extend((ramp/steps,detuning*s) for s in alphas)
    profile.append((detuned_hold,detuning))
    if ramp:
        profile.extend((ramp/steps,detuning*s) for s in reversed(alphas))
    profile.append(((1-fraction)*total_resonant,0))
    total = np.eye(4)
    for dt, delta in profile:
        total = exposure_duration(dt,delta,reference_Hz,g_Hz) @ total
    symplectic = np.block([[np.zeros((2,2)),np.eye(2)],[-np.eye(2),np.zeros((2,2))]])
    assert np.max(abs(total @ symplectic @ total.T-symplectic)) < 1e-10
    from_source = [0,2]
    gains = [np.linalg.norm(total[np.ix_(rows,from_source)],ord="fro")**2/2 for rows in [[0,2],[1,3]]]
    return {"total_us":val((total_resonant+detuned_hold+2*ramp)*1e6),
            "resonant_us":val(total_resonant*1e6),"detuned_hold_us":val(detuned_hold*1e6),
            "to_source_gain":val(gains[0]),"to_coolant_gain":val(gains[1]),
            "differential_drive_work_divided_by_seed_energy":val(sum(gains)-1)}


def calculate(data):
    source = read(HERE/data["source_constants_and_material"])
    rows = data["synthetic_static_challenge"]
    spectra, intervals = [], []
    theta = math.radians(data["maximum_probe_angle_degree"])
    for row in rows:
        bounds, interval = static_interval(row,data["maximum_each_frequency_error_kHz"],theta)
        central, _ = static_interval(row,0,0)
        bounds["point_estimate_offdiagonal_kHz2"] = central["offdiagonal_magnitude_if_aligned_kHz2"][0]
        bounds["point_estimate_local_tickle_kHz2"] = central["local_tickle_kHz2"][0]
        spectra.append(bounds)
        intervals.append(interval)
    ratio = intervals[1].ratio(intervals[0])
    rel = data["distance_fraction_error_each"]
    nominal = (rows[0]["distance_um"]/rows[1]["distance_um"])**3
    geom = Interval(nominal*((1-rel)/(1+rel))**3,nominal*((1+rel)/(1-rel))**3)
    # Alternative from 3829. Relative ratio at x=d1/d0 is x^-3+0.3(x-1).
    x0 = rows[1]["distance_um"]/rows[0]["distance_um"]
    x = Interval(x0*(1-rel)/(1+rel),x0*(1+rel)/(1-rel))
    alpha = data["alternative_ratio_at_nominal_pair_additive"]/(x0-1)
    def alternate(t): return t**(-3)+alpha*(t-1)
    assert alpha < 3/x.high**4
    alt = Interval(alternate(x.high),alternate(x.low))
    q_other = coulomb(rows[0]["distance_um"],source["constants"])*alternate(x0)
    low,high = rows[1]["unperturbed_kHz"]
    gap, trace = high**2-low**2, high**2+low**2
    other_delta = -math.sqrt(gap**2-4*q_other**2)
    h = spectra[1]["point_estimate_local_tickle_kHz2"]
    other_probe_gap = math.hypot(other_delta+h,2*q_other)
    alt_probe = values(np.sqrt([(trace+h-other_probe_gap)/2,(trace+h+other_probe_gap)/2]))
    config = data["mechanical_control"]
    k = coulomb(config["distance_um"],source["constants"])
    dynamics = {}
    for fraction in config["before_pulse_resonant_time_fractions"]:
        square = mechanical(config,k,0,1,fraction)
        refinements = [mechanical(config,k,config["raised_cosine_ramp_us"],s,fraction)
                       for s in config["refinement"]]
        gradual = [mechanical(config,k,config["second_raised_cosine_ramp_us"],s,fraction)
                   for s in config["refinement"]]
        assert abs(refinements[-2]["to_coolant_gain"]-refinements[-1]["to_coolant_gain"]) < 0.0002
        assert abs(gradual[-2]["to_coolant_gain"]-gradual[-1]["to_coolant_gain"]) < 0.0002
        dynamics[str(fraction)] = {"sharp_step_exact_constant_segment":square,
            "raised_cosine_last":refinements[-1],"successive_coolant_gains":[v["to_coolant_gain"] for v in refinements],
            "second_ramp_last":gradual[-1],"second_ramp_gains":[v["to_coolant_gain"] for v in gradual]}
    assert geom.low <= nominal <= geom.high and ratio.low <= nominal <= ratio.high < alt.low
    return {"static":spectra,"two_distance":{"fitted_absolute_coupling_ratio_interval":ratio.pair(),
            "Coulomb_geometry_interval":geom.pair(),"registered_alternative_geometry_interval":alt.pair(),
            "isospectral_second_distance_alternative_detuning_kHz2":val(other_delta),
            "isospectral_alternative_local_probe_kHz":alt_probe},
            "waveforms":dynamics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate(read(HERE/"independent_inputs.json"))
    path=HERE/"independent_results.json"
    if args.check:
        assert result==read(path)
        print("3830 independent: verified")
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
