"""Verify integer harmonic partitions and a held-out SLAC E-144 momentum bin."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def threshold(total, first):
    """Minimum 2 k.p / m_*^2 for two vertices sharing a monochromatic field."""
    return 2 / (math.sqrt(first*total)-first)


def best_split(total):
    first = min(range(1, total), key=lambda n: threshold(total, n))
    return {"first": first, "second": total-first, "two_step": threshold(total, first),
            "three_body": 8/total}


def spectrum(energy, x, first, second, eta1, eta2):
    """Return the forward laboratory approximation E ≃ beam_energy k.p_out/k.p_in."""
    a1, a2 = 1+eta1**2, 1+eta2**2
    z = first*x/(a1+first*x)
    discriminant = 1-4*a2/(second*x*z)
    if discriminant < 0:
        return None
    width = math.sqrt(discriminant)
    return [energy*z*(1-width)/2, energy*z*(1+width)/2]


def calculate(data):
    mass = data["electron_mass_MeV"]*1e6
    photon = data["hc_eV_nm"]/data["laser_wavelength_nm"]
    cosine = math.cos(math.radians(data["departure_from_head_on_deg"]))
    output = {"laser_eV": photon, "optimal_partitions":
              {str(s): best_split(s) for s in range(2, 13)}, "beam_settings": {}}
    for total in range(2, 120):
        choice = best_split(total)
        near = {max(1, math.floor(total/4)), max(1, math.ceil(total/4))}
        assert choice["first"] in near
        assert math.isclose(choice["two_step"], 8/total) == (total % 4 == 0)
    for energy in data["electron_total_energies_GeV"]:
        beta = math.sqrt(1-(mass/(energy*1e9))**2)
        x = 2*energy*1e9*photon*(1+beta*cosine)/mass**2
        real_floor = best_split(5)["two_step"]
        direct_floor = 8/5
        bands = {}
        for first in range(1, 5):
            window = spectrum(energy, x, first, 5-first, 0, 0)
            if window is not None:
                bands[f"{first}+{5-first}"] = window
        output["beam_settings"][str(energy)] = {
            "x": x, "weak_field_forward_first_photon_edge_GeV": energy*x/(1+x),
            "eta_band_direct_allowed_no_real_split_for_exactly_five":
                [math.sqrt(x/real_floor-1), math.sqrt(x/direct_floor-1)],
            "weakest_field_five_quanta_positron_windows_GeV": bands,
            "eta_point_six_quanta_windows_GeV": {
                f"{n}+{6-n}": spectrum(energy, x, n, 6-n,
                                         data["illustrative_comparison_eta"],
                                         data["illustrative_comparison_eta"]) for n in (1, 2)}
        }
    base = output["beam_settings"]["46.6"]
    assert list(base["weakest_field_five_quanta_positron_windows_GeV"]) == ["1+4"]
    assert list(output["beam_settings"]["49.1"]["weakest_field_five_quanta_positron_windows_GeV"]) == ["1+4", "2+3"]
    box = data["illustrative_flat_window"]
    lo, hi = box["rms_eta_all_vertices"]
    tol = box["relative_x_tolerance"]
    direct_margin = base["x"]*(1-tol)/(1+hi**2)-8/5
    real_margin = best_split(5)["two_step"]-base["x"]*(1+tol)/(1+lo**2)
    assert min(direct_margin, real_margin)>0
    obs = data["table_XII_46_6_GeV"]
    difference = obs["ON"]-obs["OFF_already_exposure_scaled"]
    width = obs["momentum_bin_GeV"][1]-obs["momentum_bin_GeV"][0]
    mean, error = obs["reported_density_per_GeV"]
    assert math.isclose(width*mean, difference)
    low_edge = base["weakest_field_five_quanta_positron_windows_GeV"]["1+4"][0]
    output.update(flat_window_margins_direct_and_real=[direct_margin, real_margin],
                  heldout_bin={
                      "ON_minus_scaled_OFF": difference, "printed_abs_error_counts": width*error,
                      "minimum_downward_migration_to_enter_upper_bin_edge_GeV":
                          low_edge-obs["momentum_bin_GeV"][1]
                  })
    return output


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return round(value, 10) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(calculate(json.loads((HERE/"inputs.json").read_bytes())))
    payload = (json.dumps(result, indent=2)+"\n").encode()
    target = HERE/"results.json"
    if args.check:
        assert target.read_bytes() == payload, "1969 results changed"
    else:
        target.write_bytes(payload)
    print("1969 verified", hashlib.sha256(payload).hexdigest()[:12])
