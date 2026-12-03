"""Blind high-isomer mass check and an independent calibration for the Pd line."""
import argparse
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Jaries et al. corrected table I. Offsets and errors in parts per billion.
ratio = [(3450, 42), (14622, 10), (954945243, 10), (894796098, 23),
         (1797, 27)]
gamma_low_in = (F("408.0"), F("0.3"))
tof_high_in = (F("1744"), F("9"))  # Izzo et al., TITAN, Table II


def extrema(parameters, scale, fn):
    values = [fn(*args) for args in itertools.product(
        *[(F(x) - scale*e, F(x) + scale*e) for x, e in parameters])]
    return [round(float(a), 6) for a in (min(values), max(values))]


def run():
    def high_energy(g, low, high):
        return g * high / low

    def palladium_energy(e, high, indium, pd_isomer, mass_deficit):
        return e * pd_isomer * mass_deficit / (indium * high)

    low, high, indium, pd_isomer, mass_deficit = ratio
    rulers = [gamma_low_in, low, high]
    second = [tof_high_in, high, indium, pd_isomer, mass_deficit]
    window = extrema(second, 3, palladium_energy)
    assert window[1] < 219.5
    prediction = extrema(rulers, 1, high_energy)
    assert prediction[0] <= tof_high_in[0] <= prediction[1]
    return dict(high_indium_from_gamma_keV=extrema(rulers, 0, high_energy)[0],
                high_indium_one_width_box_keV=prediction, independent_tof_keV=1744,
                pd119_from_tof_center_keV=extrema(second, 0, palladium_energy)[0],
                pd119_three_width_box_keV=window,
                minimum_shortfall_against_one_line_keV=round(219.5-window[1], 6),
                line_keV=219.8, line_one_width_keV=0.1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = run()
    path = HERE / "independent_results.json"
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8")) == data
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print("2043 high-isomer independent calibration OK")
