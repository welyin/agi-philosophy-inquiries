"""Round 3043. Fit finite GNSS data products and verify all registered inputs offline."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read_product(path, meta, names):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
    blocks = []
    for line in gzip.decompress(raw).decode("ascii").splitlines():
        if line.startswith("*"):
            blocks.append({})
        if line.startswith("P") and line[1:4] in names:
            x, y, z, clock = map(float, line[4:].split()[:4])
            assert abs(clock) < 999999 and x*x+y*y+z*z > 0
            blocks[-1][line[1:4]] = [round(math.hypot(x,y,z)*1e6), round(clock*1e6)]
    assert len(blocks) == 96 and all(set(block) == set(names) for block in blocks)
    return [[val for key in names for val in block[key]] for block in blocks]


def projected(x):
    return x - x.mean(axis=0) - x.mean(axis=1, keepdims=True) + x.mean()


def slope(x, y):
    xp = projected(x)
    norm = np.sum(xp*xp)
    return float(np.sum(xp*y)/norm)


def day_test(rows, cfg, factor_mass, date):
    v = np.array(rows, dtype=float).T
    radius, clock = v[::2]/1000, v[1::2]*1e-12
    assert radius.shape == (3,96)
    dt, gm, c = cfg["dt_s"], cfg["GM_m3_s2"], 299792458.
    pot = -gm/radius
    def integrate(p):
        return dt*(p[:,1:] + p[:,:-1])/(2*c*c)
    x, y = integrate(pot), np.diff(clock)
    xp = projected(x)
    norm = np.sum(xp*xp)
    k = slope(x,y)
    # Discrete summation by parts gives the sharp sensitivity to endpoint clock errors.
    endpoint_weights = -np.diff(np.pad(xp, ((0,0),(1,1))),axis=1)/norm
    assert abs(np.sum(clock*endpoint_weights)-k)<1e-9
    k_per_ns = np.sum(abs(endpoint_weights))*1e-9
    radial = {}
    finite_errors = {}
    speed, accel = cfg["radial_speed_and_acceleration_budget_SI"]
    r_min = float(np.min(radius)) - speed*dt/2
    R = cfg["earth_radius_m"]
    projection_gain = np.sum(abs(xp))/norm
    def quad_bound(inv_length):
        factor = gm*math.exp(-(r_min-R)*inv_length)/(1+R*inv_length)
        first = factor*(1/r_min**2 + inv_length/r_min)
        second = factor*(2/r_min**3 + 2*inv_length/r_min**2 + inv_length**2/r_min)
        return projection_gain*dt**3*(first*accel + second*speed**2)/(12*c*c)
    finite_errors["inverse_radius"] = quad_bound(0)
    for length in cfg["screen_lengths_km"]:
        ell = length*1000
        R = cfg["earth_radius_m"]
        filtered = pot*np.exp(-(radius-R)/ell)/(1+R/ell)
        radial[str(length)] = slope(x,integrate(filtered))
        finite_errors[str(length)] = quad_bound(1/ell)
    # Positive per kg ground force in units of g. Ground FF contrast is f times amplitude.
    large_ground = 1e6
    result = {"amplitude_common_potential_from_product":k,
              "halfday_slopes_same_three_clocks":[slope(x[:,:47],y[:,:47]),slope(x[:,48:],y[:,48:])],
              "endpoint_error_gain_per_ns":k_per_ns,
              "clock_endpoint_bias_ns_to_move_projection_to_0_1_2":[abs(k-i)/k_per_ns for i in (0,1,2)],
              "radii_km_by_prn":[[float(min(z)/1000),float(max(z)/1000)] for z in radius],
              "screened_projection_relative_to_inverse_radius":radial,
              "conditional_trapezoid_absolute_projection_errors":finite_errors,
              "ground_anomalous_accel_in_g_if_amplitude_1e6":factor_mass*large_ground,
              "500km_orbit_projected_amplitude_for_same_model":large_ground*radial["500"],
              "matched_template_RMS_increment_ps":np.sqrt(np.mean(xp*xp))*1e12,
              "max_centered_increment_residual_ps":float(np.max(np.abs(projected(y)-k*xp))*1e12)}
    if date=="2016-12-20":
        gains = {}
        for i,key in enumerate(cfg["window_order"]):
            e, sqrt_a = cfg["orbit_2016_noon_GPST"][key]
            a = sqrt_a**2
            r_mid=(radius[i,:-1]+radius[i,1:])/2
            xr=r_mid-r_mid.mean()
            coeff = (xr @ (x[i]-x[i].mean())) / (xr @ xr)
            # Paper Eqs.3-4 applied to an osculating Kepler reference of the same a.
            delta_t = 2*dt*gm*e/(a*(1+e)*c*c)
            specific = coeff * (2*a*e)/(2*delta_t)
            gains[key] = {"finite_day_geometry_gain":specific,
                          "uniform_kepler_instantaneous":(1+e)/(2*(1-e*e/2))}
        result["paper_style_unit_static_response_per_clock"] = gains
    return result


def calc(cfg):
    old = json.loads((HERE/cfg["training_1941"]).read_text(encoding="utf8"))
    c = old["c_m_s"]
    energy = old["h_J_s"]*old["frequency_Hz"]["Rb"]
    m = old["approx_neutral_ground_mass_u"]["Rb"]*old["u_kg_for_sensitivity"]
    f = energy/(m*c*c)
    days={date:day_test(meta["rows"],cfg,f,date) for date,meta in cfg["files"].items()}
    row=old["Rosi"]["state_resolved_eta"]
    bound=(abs(row[0])+row[1])/f
    limit=abs(cfg["clock_slope_published"][0])+cfg["clock_slope_published"][1]
    return {"gap_fraction":f,"ground_one_width_absolute_difference_in_gap_units":bound,
            "published_combined_absolute_fit_param_plus_one_width":limit,
            "nominal_first_order_force_scale_if_I_and_ground_standard":2*f*limit,
            "this_is_a_scale_not_a_multiyear_limit":True,"days":days}


def verify(actual, expected):
    if isinstance(actual,dict):
        assert actual.keys()==expected.keys()
        for key,v in actual.items():
            verify(v,expected[key])
    else:
        np.testing.assert_allclose(actual,expected,rtol=2e-9,atol=1e-24)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    p.add_argument("--raw-dir",type=Path, help="Optional local original .gz files for byte-level re-extraction")
    p.add_argument("--raw-prefix",default="",help="Optional filename prefix for locally cached original files")
    args=p.parse_args()
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.raw_dir:
        for val in data["files"].values():
            assert val["rows"]==read_product(args.raw_dir/(args.raw_prefix+val["file"]),val,data["window_order"])
    result=calc(data)
    file=HERE/"results.json"
    if args.write:
        file.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        from satellite_metadata_check import calculate as identify_clocks
        metadata = json.loads((HERE/'satellite_metadata.json').read_bytes())
        clocks = identify_clocks(metadata,None,None)
        assert clocks == json.loads((HERE/'satellite_metadata_results.json').read_bytes())
        assert all(row['reported_active_clock'] == 'RB' for row in clocks)
        verify(result,json.loads(file.read_text(encoding="utf8")))
        print("3043 verified: two dates, three satellite clocks, original free-fall readout.")
