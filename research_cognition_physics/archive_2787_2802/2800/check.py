"""Two co-orbiting thermal calibrations, one null cut and a funded emitter."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compute():
    cfg = read(HERE / "inputs.json")
    thermal = read(HERE / cfg["clock_calibration"])
    cases = read(HERE / cfg["history_results"])["cases"]
    low, high = thermal["gaps"]
    beta = math.log(2) / low
    kappa = 2 * math.pi / beta
    mass = cfg["emitter_ground_rest_energy_per_cell"]
    n = cfg["funded_cells_per_trigger"]
    dp = cfg["maximum_population_error"]
    de = cfg["relative_photon_calibration_error"]
    dw = cfg["relative_normalized_boost_weight_error"]
    extra = cfg["unassigned_measured_charge_per_cell_upper"]
    optical = cfg["hypothetical_relative_differential_optics_error"]
    radius = 1 / kappa

    def station(gap, factor, prob):
        rad = radius / factor
        energy = gap * (2 * mass + gap) / (2 * (mass + gap))
        recoil_total = mass + gap - energy
        speed = energy / recoil_total
        assert math.isclose(recoil_total**2 - energy**2, mass**2)
        local_bounds = [(prob - dp) * energy * (1 - de),
                        (prob + dp) * energy * (1 + de)]
        charge = prob * energy / factor
        charge_bounds = [local_bounds[0] * (1 - dw) / factor - extra,
                         local_bounds[1] * (1 + dw) / factor + extra]
        shots = []
        for shift in [0.0, cfg["held_out_common_emission_rapidity_shift"]]:
            eta = math.log(factor) + shift
            v_emit = rad * math.exp(eta)
            e_lab = energy * math.exp(-eta)
            assert math.isclose(kappa * v_emit * e_lab, energy / factor)
            recoil_cross = v_emit * (1 + (1 + speed) / (1 - speed))
            width = cfg["proper_rapidity_halfwidth"]
            cut_end = radius * cfg["cut_end_over_reference_radius"]
            assert v_emit * math.exp(width) < cut_end
            assert 2 * v_emit * math.exp(-width) > cut_end
            shots.append(dict(shift=shift, V=v_emit, lab_energy_per_cell=e_lab,
                              recoil_cross_over_reference_radius=recoil_cross / radius,
                              cut_end=cut_end))
        # Necessary bandwidth margin only. The full instrument still owes an
        # energy-weighted spill measurement on its actual finite window.
        time_width = cfg["proper_rapidity_halfwidth"] * rad
        margin = de * n * energy * time_width
        assert margin > 2
        return dict(population=prob, proper_beta=beta / factor,
                    total_release_per_click=n * gap,
                    cargo_share_per_click=gap, fuel_share_per_click=(n-1)*gap,
                    local_line_per_cell=energy, recoil_energy_per_cell=gap-energy,
                    mean_local_per_cell=prob*energy, local_interval=local_bounds,
                    mean_boost_per_cell=charge, boost_interval=charge_bounds,
                    pulse_width_times_spectral_allowance=margin, emissions=shots)

    anchor = station(low, 1, cfg["low_matched_population"])
    output = {}
    for name, old in cases.items():
        source = station(high, 1.5, old["resulting_high_excitation"])
        assert source["local_interval"][0] > anchor["local_interval"][1]
        a, b = anchor["boost_interval"], source["boost_interval"]
        assert a[0] > b[1]
        ratio = [b[0]/a[1], b[1]/a[0]]
        area_range = [ratio[0]*(1-optical)/(1+optical),
                      ratio[1]*(1+optical)/(1-optical)]
        assert area_range[1] < 1
        output[name] = dict(high=source, local_order_lower=source["local_interval"][0]-
                            anchor["local_interval"][1], reversed_common_order_lower=a[0]-b[1],
                            area_ratio_if_bridge=source["mean_boost_per_cell"]/
                            anchor["mean_boost_per_cell"], conditional_optical_ratio=area_range)
    # Countermodel: a second prepaid coincident pulse emitted on every high
    # setting, invisible to the primary line-only tally.
    added = 0.30
    assert all(item["high"]["boost_interval"][0]+added > anchor["boost_interval"][1]
               for item in output.values())
    return dict(round=2800, low=anchor, high_histories=output, beta=beta,
                kappa=kappa, extra_pulse_counterexample_per_cell=added,
                optical_status="conditional readout band; no measured gravitational response")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n",
                        encoding="utf-8")
    if args.check:
        assert read(path) == result
    print("2800 PASS", {k: v["area_ratio_if_bridge"]
                        for k, v in result["high_histories"].items()})
