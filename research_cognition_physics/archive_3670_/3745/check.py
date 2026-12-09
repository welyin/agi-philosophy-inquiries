"""Time modes, a held-out two-pulse visibility and finite work references."""
import argparse
import cmath
import json
from math import cos, exp, isclose, pi, sin, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def transfer(x, a, b, decay, dt):
    # Exact propagation for two identical one-pole filters on a constant input cell.
    z = decay * dt
    e = exp(-z)
    return x + (a-x)*e, x + ((b-x)+z*(a-x))*e


def packet(shape, detuning, bandwidth, pulse, end, dt):
    # ns, MHz. The input is specified at the filters, not at the room-temperature laser.
    a = b = 0j
    linewidth = bandwidth / sqrt(sqrt(2) - 1)
    decay = pi * linewidth / 1000
    signal = []
    unfiltered = []
    for i in range(round(end/dt)):
        t = (i + .5)*dt
        amplitude = (1 if shape == "square" else sin(pi*t/pulse)**2) if t < pulse else 0
        x = amplitude * cmath.exp(-2j*pi*detuning*t/1000)
        _, sample = transfer(x, a, b, decay, dt/2)
        a, b = transfer(x, a, b, decay, dt)
        unfiltered.append(x)
        signal.append(sample)
    return unfiltered, signal


def energy(z):
    return sum(abs(x)**2 for x in z)


def overlap(a, b):
    return abs(sum(x.conjugate()*y for x, y in zip(a, b))) / sqrt(energy(a)*energy(b))


def mode_response(shape, delta, cfg, dt):
    args = (cfg["filter_total_power_FWHM_MHz"], cfg["pulse_ns"], cfg["window_ns"], dt)
    x, a = packet(shape, delta, *args)
    y, b = packet(shape, 0, *args)
    gate = round(cfg["example_gate_ns"]/dt)
    return {"bare_overlap": overlap(x, y), "filtered_overlap": overlap(a, b),
            "nominal_two_stage_coherence": overlap(a, b)**2,
            "same_80ns_gates_two_stage_coherence": overlap(a[:gate], b[:gate])**2,
            "full_time_filter_efficiencies": [energy(a)/energy(x), energy(b)/energy(y)]}


def calculate():
    cfg = read("inputs.json")
    inst = read(cfg["spectrum"])
    source = read(cfg["experiment"])
    delta = 1000 * (inst["B"]["f_m_GHz"] - inst["A"]["f_m_GHz"])
    dt = cfg["step_ns"]
    shapes = {}
    for shape in cfg["packet_models"]:
        hi = mode_response(shape, delta, cfg, dt/2)
        lo = mode_response(shape, delta, cfg, dt)
        assert abs(hi["filtered_overlap"] - lo["filtered_overlap"]) < 1e-5
        shapes[shape] = hi
    p = pi * delta * cfg["pulse_ns"]/1000
    assert isclose(shapes["square"]["bare_overlap"], sin(p)/p, rel_tol=1e-7)
    threshold = read(cfg["thermal_fit"])["model"]["pair_visibility_minimum_in_one_width_input_output_box"]
    cutoff = next(n for n in range(1, 101) if cos(pi/(n+1))**2 >= threshold)
    stage_cutoff = next(n for n in range(1, 101) if cos(pi/(n+1)) >= threshold)
    # Verify the maximal adjacent-ladder coherence with the explicit sine state.
    L = cfg["battery_L"]
    v = [sqrt(2/(L+1))*sin((j+1)*pi/(L+1)) for j in range(L)]
    c = sum(x*y for x, y in zip(v, v[1:]))
    assert isclose(c, cos(pi/(L+1)), rel_tol=1e-13)
    h = inst["h_J_s"]
    energy_step = h*delta*1e6
    photon_J = h*inst["c_m_s"]/(inst["A"]["lambda_nm"]*1e-9)
    pump_photons = [e*1e-15/photon_J for e in source["rails"]["A"]["pulse_fJ"]]
    storage_seconds = source["dt_ns"]*1e-9
    residual = delta - cfg["reference_splitting_MHz"]
    single_time = cos(pi*delta*cfg["registration_bin_separation_ns"]/1000)
    return {"mechanical_gap_MHz": delta, "frequency_shifts_on_A_write_read_MHz": [-delta,delta],
            "work_quantum_J": energy_step,
            "nominal_A_pump_photons": pump_photons,
            "ideal_translated_whole_A_pulses_net_work_to_light_J":
                energy_step*(pump_photons[1]-pump_photons[0]),
            "packets": shapes, "coherence_floor_in_registered_thermal_model": threshold,
            "sine_state_intermediate": c, "two_independent_equal_sine_ladders_end": c*c,
            "minimum_equal_occupied_levels_for_independent_ladders": cutoff,
            "minimum_occupied_levels_for_one_stage_alone": stage_cutoff,
            "same_free_reference_closed_end_modulus": 1.,
            "bare_mechanical_phase_at_storage_rad": 2*pi*delta*1e6*storage_seconds,
            "free_reference_residual_phase_rad": 2*pi*residual*1e6*storage_seconds,
            "two_time_bins": {"either_single_offset_modulus": single_time,
                             "independent_both_offsets": single_time**2,
                             "paired_clock_both_offsets": 1.0}}


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            verify(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            verify(x, y)
    else:
        assert isclose(a, b, rel_tol=5e-10, abs_tol=2e-13), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate()
    if parser.parse_args().check:
        verify(result, read("results.json"))
        print("3745 filtered time modes, common work account and phase checks passed")
    else:
        print(json.dumps(result, indent=2))
