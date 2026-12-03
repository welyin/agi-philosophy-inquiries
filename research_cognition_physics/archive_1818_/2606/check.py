"""Reconstruct the two-row electric configurations, work, echoes and fringe."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results.json"


def sgn_charge(site):
    return 1 if sum(site) % 2 == 0 else -1


def edges(columns):
    return ([((r, c), (r, c + 1)) for r in range(2) for c in range(columns - 1)]
            + [((0, c), (1, c)) for c in range(columns)])


def matchings(vertices, edge_list):
    if not vertices:
        yield frozenset()
        return
    first = min(vertices)
    for k, edge in enumerate(edge_list):
        if first not in edge or not set(edge) <= vertices:
            continue
        for rest in matchings(vertices.difference(edge), edge_list):
            yield rest | {k}


def upper_label(state, columns):
    return "".join(str(abs(x)) for x in state[:columns - 1])


def divergence(field, edge_list):
    out = {}
    for value, (a, b) in zip(field, edge_list):
        out[a] = out.get(a, 0) + value
        out[b] = out.get(b, 0) - value
    return out


def route_states(start, path, edge_list, source_step):
    states = [list(start)]
    for src, dst in zip(path, path[1:]):
        edge = tuple(sorted((src, dst)))
        k = edge_list.index(edge)
        f = states[-1].copy()
        f[k] += source_step if edge == (src, dst) else -source_step
        before = divergence(states[-1], edge_list)
        after = divergence(f, edge_list)
        assert all(after[v] - before[v] == int(v == dst) - int(v == src) for v in before)
        states.append(f)
    return states


def h(value):
    return 1 + min(abs(value), 2)


def rounded(value):
    return round(value, 12)


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    old = json.loads((HERE / cfg["source_file"]).read_text(encoding="utf-8-sig"))
    ncols = old["columns"]
    sigma = old["initial_field_cost_Delta"]
    jump = old["J_over_Delta"]
    assert (ncols, sigma, jump, old["holes"]) == (
        cfg["source"]["columns"], cfg["source"]["initial_cost_Delta"],
        cfg["source"]["J_over_Delta"], cfg["source"]["holes"])
    assert cfg["source"]["k"] == 0
    ed = edges(ncols)
    occupied = {(r, c) for r in range(2) for c in range(ncols)} - set(map(tuple, old["holes"]))
    fields = {}
    for matching in matchings(occupied, ed):
        f = [sgn_charge(a) if i in matching else 0 for i, (a, _) in enumerate(ed)]
        assert all(v == (sgn_charge(z) if z in occupied else 0)
                   for z, v in divergence(f, ed).items())
        fields[upper_label(f, ncols)] = f
    assert len(fields) == 3
    left, right = cfg["charged_loop_columns"]
    path = [(1, left), (0, left), (0, right), (1, right), (1, left)]
    root = fields[cfg["source"]["initial_upper"]]
    first = route_states(root, path, ed, cfg["field_step_per_positive_hop"])
    second = route_states(first[-1], path, ed, cfg["field_step_per_positive_hop"])
    assert first[-1] == fields[cfg["source"]["target_upper"]]
    assert second[-1] not in fields.values()
    assert divergence(root, ed) == divergence(first[-1], ed) == divergence(second[-1], ed)
    energy = lambda state: sigma * sum(e * e for e in state)
    paths = [[energy(f) for f in states] for states in (first, second)]
    cell = cfg["battery"]
    battery_paths = [[cell["initial_level"] - (el - trace[0]) // cell["quantum_Delta"]
                      for el in trace] for trace in paths]
    assert all(0 <= level <= cell["max_level"] for trace in battery_paths for level in trace)
    assert paths == [[155, 124, 155, 124, 155], [155, 186, 279, 310, 403]]
    local_edge = ed.index(((1, left), (1, right)))
    detunings = []
    gains = []
    for field in (root, first[-1]):
        e = field[local_edge]
        detunings.append(sigma * ((e-1)**2-e**2))
        gains.append(jump * (h(e)+h(e-1))/2)
    assert detunings == [31, -31] and gains == [96, 96]
    omega = math.hypot(gains[0], detunings[0] / 2)
    time = math.pi / omega
    theta = (detunings[0] - detunings[1]) * time / 2
    record = []
    for periods in cfg["probe_repetitions"]:
        t = periods * time
        retained = []
        for gap, coupling in zip(detunings, gains):
            phase = cmath.exp(-0.5j*gap*t)
            retained.append(phase * (math.cos(omega*t) + 0.5j*gap/omega*math.sin(omega*t)))
            assert abs(coupling/omega * math.sin(omega*t)) < 1e-12
        amplitudes = [x/math.sqrt(2) for x in retained]
        assert abs(amplitudes[1]/amplitudes[0] - cmath.exp(1j*periods*theta)) < 1e-12
        plus = {}
        for frac in cfg["readout_phases_in_pi"]:
            phi = frac * math.pi
            # The two stop/loop amplitudes add only in the central field/payment bin.
            out = [amplitudes[0]/2, (amplitudes[1]+cmath.exp(1j*phi)*amplitudes[0])/2,
                   cmath.exp(1j*phi)*amplitudes[1]/2]
            probability = sum(abs(v)**2 for v in out)
            assert abs(probability - (0.5 + 0.25*math.cos(phi-periods*theta))) < 1e-12
            assert abs(abs(out[-1])**2-.125) < 1e-12
            plus[str(frac)] = rounded(probability)
        record.append({"periods":periods, "plus_probability_phi_over_pi":plus})
    # Both final ports count. A projective read of the high-field sector has no phase fringe.
    high_branch = 0.25
    unitary_timing_error = cfg["percent_Rabi_angle_error"]
    return {"round":2606, "model_only":True, "matching_labels":sorted(fields),
            "edge_order":"upper horizontal, lower horizontal, downward vertical, each left to right",
            "root_field":root, "first_orbit_field":first[-1],"second_orbit_field":second[-1],
            "loop_energies_Delta":paths,"work_store_levels_separate_runs":battery_paths,
            "conditional_P0_if_equiprobable":rounded(1/len(fields)),
            "detunings_Delta":detunings,"g_Delta":gains, "omega_Delta":rounded(omega),
            "return_time_Delta_over_hbar":rounded(time),"relative_phase_radians":rounded(theta),
            "readouts":record, "readout_work_cost_probability":high_branch,
            "readout_mean_net_energy_to_field_Delta":rounded(high_branch*(paths[1][-1]-paths[1][0])),
            "incoherent_mixture_plus":0.5,"upper_departure_probability_angle_error_0p01":
            rounded((gains[0]/omega*math.sin(unitary_timing_error))**2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    blob=json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    if args.check:
        if json.loads(OUT.read_text(encoding="utf-8-sig")) != result:
            raise SystemExit("results.json differs")
    else:
        OUT.write_text(blob,encoding="utf-8")
    print("PASS", hashlib.sha256(blob.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
