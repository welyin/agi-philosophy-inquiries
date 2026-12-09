"""Volume-mode work and orientation-resolved spectral shifts in a static elastic host."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    material = json.loads((HERE / data["material_input"]).read_text(encoding="utf8"))
    design = data["design"]
    h = data["constants"]["h_J_s"]
    light_speed = data["constants"]["c_m_per_s"]
    a = design["radius_m"]
    shear = design["host_shear_Pa"]
    energy = h * design["scalar_wave_speed_m_per_s"] / (2 * a)
    pressure = energy / (4 * math.pi * a**3)
    material_data = material["fujishiro_1988"]
    basal, db = material_data["r1_basal_nm_per_GPa"]
    axial, da = material_data["r1_axial_nm_per_GPa"]
    wavelength = material["r1_zero_nm"]

    def read_pressure(station, cos_sq, pressure_pa, slope=axial-basal):
        axial_pressure = pressure_pa / station**3 * (3*cos_sq - 1)/2
        dl_nm = slope * axial_pressure * 1e-9
        dnu_hz = -light_speed * 1e9 / wavelength**2 * dl_nm
        return dl_nm, dnu_hz

    outputs = []
    for station in design["relative_stations"]:
        for cos_sq in design["probe_orientations_cos_sq"]:
            shift, _ = read_pressure(station, cos_sq, design["static_cavity_GPa"]*1e9)
            _, freq = read_pressure(station, cos_sq, pressure)
            outputs.append({"radius_over_a": station, "cos_sq": cos_sq,
                            "loaded_shift_nm": shift, "quantum_shift_Hz": freq})
    amplitude_bounds = sorted(read_pressure(2, 1, pressure, slope)[1]
                              for slope in (axial-basal-da-db, axial-basal+da+db))
    assert math.isclose(outputs[0]["quantum_shift_Hz"], -2*outputs[1]["quantum_shift_Hz"])
    assert math.isclose(outputs[0]["quantum_shift_Hz"], 8*outputs[3]["quantum_shift_Hz"])
    assert outputs[2]["quantum_shift_Hz"] == 0
    dwell = 1 / (2 * math.pi * outputs[0]["quantum_shift_Hz"])
    return {"stored_quantum_J": energy, "source_pressure_Pa": pressure,
            "mean_dwell_for_one_radian_s": dwell,
            "exponential_energy_decay_Q_for_one_mean_radian": 2 * math.pi * (energy / h) * dwell,
            "wall_displacement_m": pressure*a/(4*shear),
            "elastic_stored_J": math.pi*pressure**2*a**3/(2*shear),
            "near_radial_frequency_slope_only_box_Hz": amplitude_bounds,
            "orientation_and_radius_predictions": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    if parser.parse_args().check:
        frozen = json.loads((HERE / "results.json").read_text(encoding="utf8"))
        assert result == frozen
        print("3060 cavity work, direction and distance checks verified")
    else:
        print(json.dumps(result, indent=2))
