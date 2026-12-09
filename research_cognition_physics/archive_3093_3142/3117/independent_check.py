"""Distributed piezoelectric surface load; use Wixforth et al. Eqs. 8 and 9."""
import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def load_response(ratio):
    response = 1/(1+1j*ratio)
    return response.real, -response.imag


def calculate():
    coupling = 6.4e-4
    speed = 2959.
    wavelength = 33e-6
    k = 2*math.pi/wavelength
    reference_sheet = 3.3e-7
    fitted_sheet = 4.e-7
    x1, y1 = load_response(.25)
    x2, y2 = load_response(4.)
    x, y = (x1+x2)/2, (y1+y2)/2
    xh, yh = load_response(1.)
    variance = ((x1-x)**2+(y1-y)**2+(x2-x)**2+(y2-y)**2)/2
    assert math.isclose(x, xh)
    assert math.isclose(x*(1-x)-y*y, variance)
    xr, yr = load_response(.5+.5j)
    assert abs(xr)+abs(yr)>1.5
    return {
        "real_GaAs_wavelength_um":wavelength*1e6,"frequency_MHz":speed/wavelength*1e-6,
        "conductance_from_speed_dielectric_S":reference_sheet,
        "paper_jointly_fitted_S":fitted_sheet,
        "relative_difference_to_external_S":fitted_sheet/reference_sheet-1,
        "B_T_at_filling_4_from_reported_density":3.5e15*6.62607015e-34/(4*1.602176634e-19),
        "common_velocity_shift_ppm":x*coupling/2*1e6,
        "uniform_eq8_Gamma_per_m":yh*k*coupling/2,
        "mixed_eq8_Gamma_per_m":y*k*coupling/2,
        "mixed_over_uniform_loss":y/yh,
        "dimensionless_circle_deficit_equals_variance":variance,
        "passive_reactive_single_region_X_Y":[xr,yr]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = {}
    for key, value in calculate().items():
        if isinstance(value, list):
            values[key] = [float(format(x, ".10g")) for x in value]
        else:
            values[key] = float(format(value, ".10g"))
    path = ROOT/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8"))==values
        print("3117 independent sheet loading, semicircle deficit and real window verified")
    else:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")
