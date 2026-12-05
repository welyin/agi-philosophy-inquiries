"""Two-port elastic scattering on both signs of the actual pair contact."""
import argparse
import hashlib
import json
from math import pi, sqrt, sin, cos
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def amplitudes(y, potential, passes):
    z = np.sqrt(y * y - potential)
    a = (y / z + z / y) / 2
    b = (y / z - z / y) / 2
    sine = np.sin(passes * z)
    denom = np.cos(passes * z) - 1j * a * sine
    return np.exp(-1j * passes * y) / denom, -1j * b * sine / denom


def calibrate(n, cfg):
    width = cfg["energy_relative_half_band"]
    y0 = pi * sqrt((n*n + (n+1)**2) / 2)
    strength = pi*pi * (2*n+1)/2
    length = sqrt(strength/2)
    energy = y0*y0/strength
    delta = pi / (4 * (sqrt((n+.5)**2+.25) + n+.5))
    x = np.linspace(-1., 1., cfg["packet_points"])
    y = y0 * np.sqrt(1 + width*x)
    probability = np.cos(pi*x/2)**2
    weights = probability / probability.sum()
    max_offset = y0 * (1-sqrt(1-width))
    result = {}
    for passes in (1, 2):
        amplit = [amplitudes(y, sign*strength, passes) for sign in (1,-1)]
        t0 = np.array([amplitudes(y0, sign*strength, passes)[0] for sign in (1,-1)])
        target = np.exp(-1j*passes*pi*np.array([1,-1])/2)
        np.testing.assert_allclose(t0,target*np.exp(-1j*passes*delta),atol=2e-12)
        bandwidth_bound = 0.
        delays = []
        for sign, (t,r), tcenter in zip((1,-1),amplit,t0):
            np.testing.assert_allclose(abs(t)**2 + abs(r)**2,1,atol=1e-12)
            s = (1-sign/(energy*(1-width)))**(-.5)
            smax = max(1.,s)
            a = (s + 1/s)/2
            b = abs(s-1/s)/2
            bound = passes * max_offset * np.hypot(abs(s-1)+(a-1)*smax,b*smax)
            bandwidth_bound = max(bandwidth_bound, bound)
            assert max(np.hypot(abs(t-tcenter),abs(r))) <= bound+1e-12
            velocity = sqrt(2*energy)
            delay = passes * length / velocity * sign/(2*(energy-sign))
            step = 2e-6
            az = [amplitudes(y0*sqrt(1+j*step/energy),sign*strength,passes)[0]
                  for j in (-1,1)]
            measured = np.angle(az[1]*az[0].conjugate())/(2*step)
            assert abs(measured-delay)<2e-7
            delays.append(delay)
        (tp,rp),(tm,rm) = amplit
        if passes == 1:
            data = {"blank_to_00_all_directions":float(weights@(abs(tp-tm)**2+abs(rp-rm)**2)/4),
                    "blank_to_00_at_return_port":float(weights@abs(tp-tm)**2/4)}
        else:
            tbar,rbar=(tp+tm)/2,(rp+rm)/2
            data = {"encoded_entanglement_fidelity_all_ports":float(weights@(abs(3-tbar)**2+abs(rbar)**2)/16),
                    "center_entanglement_fidelity":1-.75*sin(delta)**2,
                    "center_half_diamond":sin(delta)}
        data.update({"transmission_group_delays_g_over_hbar":delays,
                     "eigenbranch_reflection_probabilities":[float(weights@abs(q[1])**2) for q in amplit],
                     "packet_joint_distance_to_center_upper":float(bandwidth_bound),
                     "all_partner_joint_trace_distance_to_goal_upper":min(1.,bandwidth_bound+sin(passes*delta/2))})
        result[str(passes)] = data
    distance = cfg["readout_path_over_L"] * length
    velocity = sqrt(2*energy)
    ktime = distance/velocity
    spread = ktime*(1/sqrt(1-width)-1)
    sigma_bound = np.hypot(pi/(2*width*energy),spread)
    result.update({"n":n, "energy_over_g":energy,"L_sqrt_mu_g_over_hbar":length,
                   "single_pass_common_active_phase_error_rad":delta,
                   "free_arrival_mean_nominal_hbar_over_g":ktime,
                   "free_arrival_rms_about_nominal_upper":sigma_bound,
                   "return_window_halfwidth_hbar_over_g":cfg["window_standard_deviation_multiples"]*sigma_bound,
                   "missed_designated_return_window_probability_upper":
                       (1/cfg["window_standard_deviation_multiples"]+
                        result["2"]["packet_joint_distance_to_center_upper"])**2})
    return result


def compact(x):
    if isinstance(x,dict):
        return {k:compact(v) for k,v in x.items()}
    if isinstance(x,list):
        return [compact(v) for v in x]
    if isinstance(x, (np.floating,float)):
        return float(format(x,".10g"))
    return x


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    check = arg.parse_args().check
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    old = json.loads((HERE/cfg["source"]).read_text(encoding="utf-8-sig"))
    assert old["source_initial"]=="1111" and old["source_active"]=="0220"
    prior = json.loads((HERE/cfg["source_results"]).read_text(encoding="utf-8"))
    assert prior["logical_00_phase_after_source_return"] == -1
    data = compact({"round":2519,"all_launched":True,
                    "cases":[calibrate(n,cfg) for n in cfg["resonance_n"]]})
    payload=(json.dumps(data,indent=2,sort_keys=True)+"\n").encode()
    dest=HERE/"results.json"
    if check:
        assert json.loads(dest.read_bytes()) == data
    else:
        dest.write_bytes(payload)
    print("2519 main",hashlib.sha256(payload).hexdigest()[:12])


if __name__=="__main__":
    main()
