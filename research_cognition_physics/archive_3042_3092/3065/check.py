"""Suspended symmetric source: centre recoil, exterior potential, and freefall."""
import argparse
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent


def axial(mass, f, a, r, gravity):
    """Right-loaded minus left-loaded, as measured at a fixed positive axial station."""
    if r <= (1 + f) * a:
        raise ValueError("station must be outside source")
    # Factoring the difference is essential for a physical energy fraction below 1e-29.
    small = (r - a*(1-f)) * (r + a*(1-f))
    large = (r - a*(1+f)) * (r + a*(1+f))
    potential = 4 * gravity * mass * f * (1-f*f) * a**3 / (small*large)
    acceleration = 2 * r * potential * (1/small + 1/large)
    return potential, acceleration


def exterior_direct(mass, f, a, x, y, gravity):
    """Sum all four fields without the multipole approximation; use high precision."""
    with localcontext() as ctx:
        ctx.prec = 90
        mass, f, a, x, y, gravity = (Decimal(str(val)) for val in (mass, f, a, x, y, gravity))
        phi = gx = gy = Decimal(0)
        for branch in (-1,1):
            for end in (-1,1):
                weight = mass*(1+branch*end*f)/2
                pos = a*(end-branch*f)
                dx = x-pos
                radius = (dx*dx+y*y).sqrt()
                phi -= branch*gravity*weight/radius
                gx -= branch*gravity*weight*dx/radius**3
                gy -= branch*gravity*weight*y/radius**3
        return float(phi), float(gx), float(gy)


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    model = cfg["finite_model"]
    mass, a, f = model["mass_total"], model["a"], model["energy_mass_fraction"]
    axial_probes = []
    for ratio in model["axial_stations_over_a"]:
        r = ratio*a
        potential, acc = axial(mass,f,a,r,1)
        direct, dx, _ = exterior_direct(mass,f,a,r,0,1)
        assert math.isclose(direct, potential, rel_tol=1e-12) and math.isclose(dx, acc, rel_tol=1e-12)
        axial_probes.append({"r_over_a":ratio,"potential_R_minus_L":potential,
                             "radius_times_accel_over_odd_clock_potential":r*acc/potential,
                             "free_accel_R_minus_L":acc,"fixed_midpoint_source_only":-2*mass*f*a/(r*r-a*a)})
    eq = exterior_direct(mass,f,a,0,model["equatorial_radius_over_a"]*a,1)
    assert eq[0] == 0 and eq[1] > 0 and eq[2] == 0
    real_data = json.loads((HERE/cfg["material_data"]).read_text(encoding="utf8"))
    kev = real_data["ru_spectrum_kev"][0]
    scale, constants = cfg["scale_estimate"], cfg["constants"]
    c = constants["c_m_s"]
    ratio = kev * 1e3 * constants["eV_J"] / (c*c*scale["total_kg"])
    readings = [axial(scale["total_kg"], ratio, scale["half_separation_m"], r, constants["G_SI"])
                for r in scale["station_radii_m"]]
    for r, (pot, accel) in zip(scale["station_radii_m"],readings):
        independent = exterior_direct(scale["total_kg"],ratio,scale["half_separation_m"],r,0,constants["G_SI"])
        assert math.isclose(independent[0],pot,rel_tol=1e-12)
    return {"model_recoil_over_half_span":-2*f,"axial_probes":axial_probes,
            "equatorial_potential_and_acceleration_xy":list(eq),
            "rms_ballast_over_a_for_zero_octupole":math.sqrt((1-2*f)/3),
            "illustrative_energy_mass_fraction":ratio,
            "illustrative_midpoint_shift_m":-2*ratio*scale["half_separation_m"],
            "illustrative_double_clock_fraction":(readings[0][0]-readings[1][0])/c**2,
            "illustrative_inner_probe_delta_acceleration_m_s2":readings[0][1]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = run()
    if parser.parse_args().check:
        frozen = json.loads((HERE/"results.json").read_text(encoding="utf8"))
        assert data == frozen
        print("3065 complete-source recoil, clock and probe checks verified")
    else:
        print(json.dumps(data, indent=2))
