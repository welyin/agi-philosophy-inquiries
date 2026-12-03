"""Transfer isomer excitation energies using charge-matched cyclotron ratios."""

import argparse
import hashlib
import itertools
import json
from decimal import Decimal as D
from pathlib import Path


HERE = Path(__file__).resolve().parent


def interval(pair, width):
    centre, deviation = map(D, pair)
    return centre - width * deviation, centre + width * deviation


def endpoints(values):
    return [float(round(v, 9)) for v in (min(values), max(values))]


def result(data):
    spectra = data["spectroscopy_keV"]
    boxes = {}
    for width in data["box_widths"]:
        ranges = [interval(data["ratios"][key], width) for key in (
            "Pd115g_Cs133", "Pd115m_Cs133", "Pd119g_Pd119m",
            "Pd119m_Cs133", "In127g_Cs133", "In127m1_In127g")]
        p115, p119, d0, d1, d2 = [], [], [], [], []
        for rg, rm, rgi, ric, rgc, rig, e in itertools.product(
                *ranges, interval(spectra["In127_calibration"], width)):
            d115 = rm - rg
            d119 = ric * (1 - rgi)
            d127 = rgc * (rig - 1)
            assert min(d115, d119, d127) > 0
            d0.append(d127)
            d1.append(d115)
            d2.append(d119)
            p115.append(e * d115 / d127)
            p119.append(e * d119 / d127)
        lo, _ = interval(spectra["Pd119_low"], width)
        hi, _ = interval(spectra["Pd119_high"], width)
        gap = lo + hi - max(p119)
        boxes[str(width)] = {
            "mass_splits_in_Cs_ppb_127_115_119": [
                endpoints([x * D(10)**9 for x in arr]) for arr in (d0, d1, d2)],
            "predicted_115_keV": endpoints(p115),
            "predicted_119_keV": endpoints(p119),
            "119_two_line_minimum_shortfall_keV": float(round(gap, 9)),
            "119_high_line_alone_minimum_shortfall_keV": float(round(hi-max(p119), 9)),
            "119_min_scale_factor_for_two_line_assignment": float(round((lo+hi)/max(p119), 9)),
        }
        assert hi > max(p119)
        if width:
            assert min(p115) < D(spectra["Pd115_level_evaluated"][0]) < max(p115)
            assert min(p115) < D(spectra["Pd115_photon"][0]) < max(p115)
    x, y, z = map(lambda v: D(str(v)), data["In127_line_centres_keV"])
    assert x - y - z == D(spectra["In127_calibration"][0])
    preparations = []
    for population, eff_g, eff_m in (("0.5", "0.4", "0.4"), ("0.2", "0.25", "1")):
        pop, eg, em = map(D, (population, eff_g, eff_m))
        accepted = [(1-pop)*eg, pop*em]
        assert accepted == [D("0.2"), D("0.2")]
        preparations.append({
            "excited_fraction_before_selection": float(pop),
            "efficiencies_g_m": [float(eg), float(em)],
            "counts_per_incident_g_m": list(map(float, accepted)),
            "mean_Pd119_internal_energy_above_ground_keV": round(
                float(pop)*boxes["0"]["predicted_119_keV"][0], 8),
        })
    return {
        "round": 2043, "box_width_is_marginal_not_joint_confidence": True,
        "In127_check_from_line_centres_keV": float(x-y-z),
        "selection_counterexample_not_experimental_efficiencies": preparations,
        "boxes": boxes
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    answer = result(data)
    payload = (json.dumps(answer, ensure_ascii=False, indent=2) + "\n").encode()
    dest = HERE / "results.json"
    if args.check:
        if dest.read_bytes().replace(b"\r\n", b"\n") != payload:
            raise SystemExit("Stored results differ")
    else:
        dest.write_bytes(payload)
    print("2043 verified", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
