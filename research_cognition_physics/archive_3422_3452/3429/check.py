"""Physical local exchange sequence, comoving spectral response and laboratory sidebands."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def exchange_layers(cells, width, duration):
    # Distinct rails are physical modes. Record the actual quantum phases per gate.
    modes = 2*cells
    x = np.arange(cells)
    angle = width*duration
    total = np.eye(modes, dtype=complex)
    for offset in (0, 1, 0, 1):
        # B_x <-> A_(x+offset). Local hopping is J(a^dagger b + h.c.).
        a, b = (x+offset) % cells, cells+x
        layer = np.cos(angle)*np.eye(modes, dtype=complex)
        layer[a, b] = layer[b, a] = -1j*np.sin(angle)
        total = layer @ total
    expected = np.zeros_like(total)
    expected[(x+2) % cells, x] = 1
    expected[cells+(x-2) % cells, cells+x] = 1
    # Induced two-fermion amplitude, including the sign across the periodic cut.
    initial = [1, cells-1]
    final = sorted((i+2) % cells for i in initial)
    amp = np.linalg.det(total[np.ix_(final, initial)])
    assert abs(amp+1)<1e-13
    return {
        "max_unitary_translation_error": float(np.max(abs(total-expected))),
        "ordered_pair_boundary_amplitude": float(amp.real),
    }


def pulse_test(q, cfg, rest, ratio, j, masses):
    tau, tg = cfg["dwell"], cfg["gate_duration"]
    period = tau+cfg["gates"]*tg
    d = cfg["cell_shift"]
    kz = cfg["pulse_initial_kz_bin"]*q
    band = lambda k: rest.trace_kernel(k, ratio, j)[0]
    m = min(masses)
    e0 = math.hypot(m, band(kz))
    e1 = math.hypot(e0, band(q))
    gap = e0+e1
    # Spin-summed transverse projector trace, per identical current channel.
    gy = rest.trace_kernel(0., ratio, j)[1]
    vertex = gy**2 * (1+e0/e1)
    periods = cfg["periods"]
    def line(replica):
        lam = gap-2*math.pi*replica/tau
        omega = (d*q+tau*lam)/period
        def strength(drive):
            detuning = gap-drive
            integ = np.exp(.5j*detuning*tau)*np.sinc(detuning*tau/(2*np.pi))
            phased_sum = np.mean(np.exp(1j*(gap-lam)*tau*np.arange(periods)))
            return float(abs(integ*phased_sum)**2)
        return {"replica":replica,"comoving_frequency":lam,"laboratory_frequency":omega,
                "lab_relative_transition_weight":strength(omega),
                "compensated_relative_transition_weight":strength(lam)}
    alias, main = line(1), line(0)
    assert alias["lab_relative_transition_weight"]>5e-4
    assert alias["compensated_relative_transition_weight"]<1e-25
    return {"light_pair_gap":gap,"q":q,"transverse_vertex_trace":vertex,
            "finite_train_periods":periods,"first_alias":alias,"carrier":main}


def compute(cfg):
    spec = importlib.util.spec_from_file_location("rest3413", HERE/cfg["rest_spectrum"])
    rest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rest)
    root = json.loads((HERE/cfg["material"]).read_bytes())[-1]["root"]
    tau, tg, gates, d = (cfg[k] for k in ("dwell","gate_duration","gates","cell_shift"))
    assert gates == 4 and d == 2
    period = tau+gates*tg
    ratio, j = -math.tan(root["angle"]), math.cos(root["angle"])
    k = math.pi*((np.arange(cfg["mesh"])+.5)/cfg["mesh"]-.5)
    masses = root["masses"]
    channels = rest.response(ratio,j,masses,k)["channels_heavy_light"]
    shift, clock = d/period, tau/period
    waves = []
    for q in cfg["holdout_q"]:
        mode = rest.finite_wave(ratio,j,masses,k,channels,q)
        w = mode["response_kernel_zero"]
        waves.append({"q":q,"rest_zero":w,"forward":shift*q+clock*w,"backward_signed":shift*q-clock*w})
    speed = math.sqrt(root["squared_matter_speed"])
    width = math.pi/(2*tg)
    return {"period":period,"gate_J":width,"gate_pulse_area_per_period":width*gates*tg,
            "dwell_fraction":clock,"drift":shift,"low_energy_characteristics":[shift-clock*speed,shift+clock*speed],
            "exchanges":exchange_layers(cfg["device_x_cells"],width,tg),
            "rest_clock_lines":masses,"translated_clock_lines_unfolded":[clock*m for m in masses],
            "transverse_zeros_in_specified_drive":waves,
            "pulse_holdout":pulse_test(2*math.pi/cfg["device_x_cells"],cfg,rest,ratio,j,masses)}


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert near(result,json.loads(path.read_bytes()))
        print("3429 physical exchanges, retimed zeros and finite pulse sideband verified.")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
