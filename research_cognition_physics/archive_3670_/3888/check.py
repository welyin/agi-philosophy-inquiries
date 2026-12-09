"""Bound 80 K kinetic clock shifts without selecting a phonon DOS."""
import argparse
import itertools
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def predictions(c):
    ref = json.loads((HERE/c["constants"]).read_text(encoding="utf8"))
    mass = ref["isotope_mass_u"] * ref["atomic_mass_unit_kg"]
    speed, hbar = ref["speed_m_s"], ref["hbar_J_s"]
    meV = c["meV_J"]
    k = ref["kB_J_K"] / meV
    recoil = (c["gamma_eV"] * 1000)**2 * meV / (2 * mass * speed**2)
    vel_unit = meV / (2 * mass * speed) * 1000
    rows = c["sample_rows_bulk_55_28_10"]
    cold, zero = c["cold_K"], c["bulk_zero_K"]

    def reference_U(U,F,S,force):
        hot = (U-F)/(k*S)
        rms = hbar * math.sqrt(force/mass) / meV
        # 3887 lower bound on C/k, monotone with T. Upper bound is 3.
        cap_min = 3*k * math.exp(-rms**2/(12*(k*min(hot,zero))**2))
        diff = hot-zero
        correction = (3*k*diff, cap_min*diff)
        return U-max(correction), U-min(correction)

    def cold_U(f,force,U,F,S):
        hot = (U-F)/(k*S)
        target = -math.log(f)/recoil
        low, high = 0., 200.
        for _ in range(65):
            E = (low+high)/2
            if 1/(E*math.tanh(E/(2*k*hot))) > target:
                low = E
            else:
                high = E
        emin = (low+high)/2
        erms = hbar * math.sqrt(force/mass) / meV
        assert emin <= erms
        def thermal(E):
            return 1.5*E/math.tanh(E/(2*k*cold))
        return thermal(emin), thermal(erms), emin, erms

    def two_frequency(vals, weight):
        f,force,U,F,S = vals
        hot = (U-F)/(k*S)
        rms = hbar * math.sqrt(force/mass) / meV
        target = -math.log(f) / recoil
        def high_E(low_E):
            return math.sqrt((rms**2-weight*low_E**2)/(1-weight))
        def average(func, low_E):
            return weight*func(low_E) + (1-weight)*func(high_E(low_E))
        def j(E):
            return 1/(E*math.tanh(E/(2*k*hot)))
        lo,hi = 0.,rms
        for _ in range(70):
            mid=(lo+hi)/2
            if average(j, mid)>target:
                lo=mid
            else:
                hi=mid
        low_E=(lo+hi)/2
        assert abs(average(j,low_E)/target-1)<1e-10
        def thermal(E):
            return 1.5*E/math.tanh(E/(2*k*cold))
        def heat_capacity(E):
            x=E/(2*k*hot)
            return 3*(x/math.sinh(x))**2
        return {"weights":[weight,1-weight],"energies_meV":[low_E,high_E(low_E)],
                "cold_U_meV":average(thermal,low_E),
                "hot_Cv_in_kB":average(heat_capacity,low_E)}

    def values(row, offsets):
        return [row[1+2*j] + offsets[j]*row[2+2*j] for j in range(5)]

    def bulk_transfer(vals):
        _,force,U,F,S = vals
        return reference_U(U,F,S,force)

    def shifts(hot, cold_range):
        return [(hot[0]-cold_range[1])*vel_unit,(hot[1]-cold_range[0])*vel_unit]

    bulk = rows[0]
    reference = bulk_transfer(values(bulk,[0]*5))
    corners = list(itertools.product((-1,1), repeat=5))
    ref_corners = [bulk_transfer(values(bulk,signs)) for signs in corners]
    result = {}
    for row in rows:
        mid = values(row,[0]*5)
        energies = cold_U(*mid)
        vel = shifts(reference,energies)
        two_mode = []
        for weight in c["two_mode_low_weights"]:
            witness = two_frequency(mid,weight)
            # The midpoint of a known narrow interval for the 300 K zero
            # removes any arbitrary sample-dependent line-centre offset.
            witness["shift_mm_s_at_reference_midpoint"] = (
                sum(reference)/2 - witness["cold_U_meV"]) * vel_unit
            assert vel[0] <= witness["shift_mm_s_at_reference_midpoint"] <= vel[1]
            two_mode.append(witness)
        extreme = []
        for i, signs in enumerate(corners):
            # The bulk row supplies both measurements if compared to itself.
            for hot in ([ref_corners[i]] if row[0]=="bulk" else ref_corners):
                extreme.append(shifts(hot,cold_U(*values(row,signs))))
        span = [min(p[0] for p in extreme), max(p[1] for p in extreme)]
        observed, width = row[-2:]
        result[row[0]] = {
            "T_vdos_from_table_centers_K":(mid[2]-mid[3])/(k*mid[4]),
            "mean_E_lower_and_rms_E_meV":list(energies[2:]),
            "cold_U_bounds_meV":list(energies[:2]),
            "conditional_velocity_interval_mm_s":vel,
            "corner_sensitivity_mm_s":span, "two_frequency_designs":two_mode,
            "observed_minus_interval_mm_s":[observed-vel[1],observed-vel[0]],
            "center_inside":vel[0] <= observed <= vel[1],
            "one_printed_width_overlaps":observed+width >= vel[0] and observed-width <= vel[1]}
        if row[0] in c["room_temperature_CEMS_supplement_table_S2_mm_s"]:
            hot_line, hot_width = c["room_temperature_CEMS_supplement_table_S2_mm_s"][row[0]]
            own_reference = bulk_transfer(mid)
            delta = (sum(own_reference)/2 - two_mode[0]["cold_U_meV"]) * vel_unit
            result[row[0]]["same_film_change_300_to_80K"] = {
                "predicted_difference_interval_mm_s": shifts(own_reference, energies),
                "two_mode_predicted_difference_mm_s": delta,
                "observed_difference_mm_s": observed-hot_line,
                "difference_width_if_uncorrelated_mm_s": math.hypot(width,hot_width),
                "difference_width_for_unknown_correlation_mm_s":
                    [abs(width-hot_width), width+hot_width],
                "cold_center_using_same_film_room_center_mm_s": hot_line+delta,
                "residual_cold_minus_predicted_mm_s": observed-hot_line-delta}
    return {"recoil_energy_meV":recoil,"bulk_U_at_reference_300K_meV":reference,
            "rows":result}


def tidy(value):
    if isinstance(value,dict):
        return {k:tidy(x) for k,x in value.items()}
    if isinstance(value,(list,tuple)):
        return [tidy(x) for x in value]
    return round(value,7) if isinstance(value,float) else value


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-supplement",type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source_supplement:
        assert hashlib.sha256(args.source_supplement.read_bytes()).hexdigest()==cfg["supplement_sha256"]
    result=tidy(predictions(cfg))
    dest=HERE/"results.json"
    if args.check:
        assert result==json.loads(dest.read_text(encoding="utf8"))
        print("3888 independent low-temperature velocity intervals verified")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
