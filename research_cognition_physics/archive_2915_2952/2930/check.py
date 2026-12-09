"""Use one source inventory for an ordered pulse, a ladder loop, and Gibbs heat."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EYE5 = np.eye(5)
EYE15 = np.eye(15)
T = np.sqrt([4, 6, 6, 4])/2
X = np.diag(np.arange(-2, 3)/2)
D = np.kron(np.eye(3), X)


def row(forward):
    return np.diag(forward, -1) + np.diag(np.conj(forward), 1)


def ladder(v, source, real_control):
    centre = T + source
    if real_control:
        centre = np.abs(centre)
    h = np.kron(np.eye(3), row(T)).astype(complex)
    h[5:10, 5:10] += row(centre) - row(T)
    return h + v * np.kron(row(np.full(2, 1/math.sqrt(2))), EYE5)


def ordered(source, htime):
    w = row(source)
    vals, basis = np.linalg.eigh(w)
    finite = (basis * (np.sin(htime*vals)/htime)) @ basis.conj().T
    e, u = np.linalg.eigh(row(T))
    g, f = u[:, 0], u[:, 2]
    reads = []
    for tau in [math.pi, math.pi/2, math.pi/4]:
        prop = (u*np.exp(-1j*tau*e)) @ u.T
        ref = np.vdot(f, X@prop@X@g)
        amps = [np.vdot(f, X@prop@k@g) for k in (w, finite)]
        ideal, pulsed = [float((1j*ref.conj()*a).real) for a in amps]
        reads.append({"wait":tau,"original_difference":ideal,"finite_after_scaling":pulsed,
                      "actual_raw_difference":pulsed*htime**2})
    return reads, float(np.max(np.abs(vals)))


def meter(h, p):
    ev, states = np.linalg.eigh(h)
    initial, final = states[:, 0], states[:, 2]
    gap = ev[2]-ev[0]
    interaction = p["meter_hop"]*D
    joint = np.block([[h, interaction], [interaction, h+gap*EYE15]])
    ej, sj = np.linalg.eigh(joint)
    launch = np.r_[0*initial, initial]
    sink = np.r_[final, 0*final]
    amplitude = np.vdot(sink, sj @ (np.exp(-1j*(ej-ej[0])*p["exposure"]) * (sj.conj().T@launch)))
    return {"gap":float(gap), "P":float(abs(amplitude)**2),
            "absolute_dipole":float(abs(np.vdot(final, D@initial))),
            "preparation_gap":float(min(np.diff(ev)[:3])),
            "joint_norm":float(max(abs(ej)))}


def compute(p):
    base8, base9 = [json.loads((HERE/path).read_bytes()) for path in p["baseline_files"]]
    counts = np.array(p["central_counts"])
    assert p["central_counts"] == base8["candidate_source_counts"] and sum(counts) == p["source_total"]
    assert p["vertical"] == base9["vertical_frequencies"] and p["exposure"] == base9["exposure"]
    weights = (counts[:-1]+counts[1:])/(2*p["source_total"])
    g = p["training_ordered_DW"] * 16/(3*weights[0])
    rx, ry = p["synthetic_outer_X"], p["synthetic_outer_Y"]
    length = math.hypot(rx, ry)
    outer = math.asin(length) * complex(-ry, rx)/(2*p["dt_outer_ramsey"]*length)
    source = outer*weights/weights[0]
    mode = abs(outer)/(g*weights[0])
    assert abs(mode-1) < 1e-13
    edges = T+source
    phase = np.angle(edges)
    geometric = ((1+np.sin(phase))/2).tolist()
    for x, y in [(0,0), (1,0), (0,1), (1,1)]:
        added = x*T + y*source
        alternate = added + x*y*(np.abs(edges)-T-source)
        if not x*y:
            assert np.allclose(added,alternate)
        else:
            assert np.allclose(np.abs(added),alternate)
    reads, wn = ordered(source,p["pulse_duration"])
    dmax = math.sqrt(6)/8 * p["pulse_duration"]**2 * wn**3/6
    assert abs(reads[0]["original_difference"]-base8["synthetic_training_raw_plus_minus_probability"]) < 1e-12
    assert all(abs(r["original_difference"]-r["finite_after_scaling"]) <= dmax for r in reads)
    base_eps = 0.53*math.sqrt(2)*p["outer_XY_component_halfwidth"]
    h_eps = 4*base_eps + p["aggregate_other_H_error"]
    joint_eps = 3*h_eps + p["extra_joint_meter_error"]
    max_j = 0.0
    out = []
    heat = None
    for v in p["vertical"]:
        h, control = [ladder(v,source,b) for b in (False, True)]
        spectral = [np.linalg.eigvalsh(m) for m in (h,control)]
        # Eight oriented plaquettes; each closed four-edge loop has four cyclic starts.
        moment = sum(8*2*(v/math.sqrt(2))**2*T*(np.abs(edges)-edges.real))
        direct = float(sum(spectral[1]**4)-sum(spectral[0]**4))
        assert math.isclose(moment, direct, rel_tol=1e-9)
        m, c = meter(h,p), meter(control,p)
        assert c["P"] < 1e-17
        parity = np.kron(np.eye(3),np.fliplr(np.eye(5)))
        _, control_states = np.linalg.eigh(control)
        for idx in (0,2):
            assert np.linalg.norm(parity@control_states[:,idx]-control_states[:,idx]) < 1e-10
        max_j = max(max_j,m["joint_norm"],c["joint_norm"])
        out.append({"vertical":v, "coupled":m,"same_modulus_control":c,
                    "Tr_H4_real_minus_flux":float(moment)})
        if v == p["thermal_v"]:
            temps = [p["thermal_beta_hot"],p["thermal_beta_cold"]]
            items = []
            for levels in spectral:
                u_values, z_values = [], []
                for beta in temps:
                    w = np.exp(-beta*levels)
                    z_values.append(float(sum(w)))
                    u_values.append(float(np.average(levels,weights=w)))
                items.append({"U_hot_cold":u_values, "Z_hot_cold":z_values,
                              "heat":u_values[0]-u_values[1]})
            thermal_gap = items[0]["heat"]-items[1]["heat"]
            M = p["thermal_energy_abs_bound"]
            beta_eps = p["thermal_beta_error_each"]
            assert max(np.max(np.abs(levels)) for levels in spectral)+h_eps < M
            pair_sampling = 4*M*math.sqrt(math.log(8/p["thermal_family_failure"])/(2*p["thermal_launches_per_endpoint"]))
            thermal_hw = pair_sampling + sum(
                h_eps + M*math.expm1(2*beta*h_eps) + M*M*beta_eps
                + 2*M*p["thermal_trace_distance_each"]+p["thermal_energy_meter_bias_each"]
                for beta in temps)
            assert 2*thermal_hw < abs(thermal_gap)
            heat = {"flux":items[0],"control":items[1],"difference":thermal_gap,
                    "heat_sampling_halfwidth":pair_sampling,"heat_total_halfwidth":thermal_hw}
    stat = math.sqrt(math.log(12/p["port_family_failure"])/(2*p["port_setting_launches"]))
    port_hw = stat + 2*p["port_input_output_error_each"] + 2*p["exposure"]*joint_eps + 2*(max_j+joint_eps)*p["clock_error"]
    assert all(r["coupled"]["P"] > 2*port_hw for r in out)
    return {"source_g":g,"rate_in_hopping_units":mode,"forward_source_imaginary":source.imag.tolist(),
            "geometric_phase_left_to_right":phase.tolist(),"geometric_quadrature_probability":geometric,
            "ordered_sine_receipts":reads, "ordered_rescaled_bias_bound":dmax,
            "source_norm":wn, "source_outer_complex_error":base_eps,"static_H_error":h_eps,
            "port_joint_H_error":joint_eps,"port_total_halfwidth":port_hw,
            "ports_and_moments":out,"thermal":heat}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys() == y.keys()
        for key,value in x.items():
            compare(value,y[key])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for v,w in zip(x,y):
            compare(v,w)
    else:
        assert math.isclose(x,y,rel_tol=2e-9,abs_tol=5e-12),(x,y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ops=ap.add_mutually_exclusive_group()
    ops.add_argument("--write",action="store_true")
    ops.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")
    else:
        compare(result,json.loads(path.read_bytes()))
    print("2930: signed-pulse, coupled-loop, heat and endpoint checks passed")
