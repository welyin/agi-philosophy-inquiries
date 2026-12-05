"""Independent daily-date holdout. Inputs are archived PTB daily means in 1e-17."""
import argparse
import csv
import hashlib
import io
import json
import math
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
DATA = CFG["ptb"]
SCALE = DATA["unit_fraction"]
C = 299792458
DOT = lambda a, b: math.fsum(x*y for x, y in zip(a, b, strict=True))


def archive_check(blob):
    assert hashlib.sha256(blob).hexdigest() == DATA["zip_sha256"]
    with ZipFile(io.BytesIO(blob)) as archive:
        raw = archive.read("ratio_data.csv")
        assert hashlib.sha256(raw).hexdigest() == DATA["ratio_csv_sha256"]
        lines = [s for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
        start = lines.index(DATA["columns"])+1
        assert lines[start:] == DATA["rows"]
        for filename, n in DATA["accepted_second_counts"].items():
            samples = [float(s) for s in archive.read(filename).splitlines() if s.strip()]
            assert len(samples) == n and all(math.isfinite(s) for s in samples)


def load_rows():
    reader = csv.DictReader([DATA["columns"], *DATA["rows"]], delimiter=";")
    rows = []
    for row in reader:
        day = datetime.strptime(row.pop("Date"), "%d.%m.%Y").date().toordinal()
        group = row.pop("Campaign")
        values = {k: float(v) for k, v in row.items()}
        # Published rounded errors: distinguish systematic totals from their components.
        for clock in ["Sr1", "Sr2"]:
            assert abs(values["u_"+clock]-math.hypot(values["u_"+clock+"_noL"],
                       values["u_"+clock+"_L"])) < .015
        assert abs(values["u_tot"]-math.hypot(*(values[k] for k in
                   ("u_stat","u_Sr1","u_Sr2","u_grav")))) < .017
        rows.append((day,group,values))
    assert len(rows)==15 and SCALE==1e-17
    assert [v[1] for v in rows]==["Local 1"]*5+["Remote"]*5+["Local 2"]*5
    return rows


def solve():
    rows=load_rows()
    days=[r[0]-rows[0][0] for r in rows]
    names=[r[1] for r in rows]
    vals=[r[2] for r in rows]
    y=[v["Sr2-Sr1"] for v in vals]
    groups=["Local 1","Remote","Local 2"]
    def weights(group):
        inverse=[1/v["u_tot"]**2 if name==group else 0 for name,v in zip(names,vals)]
        return [w/sum(inverse) for w in inverse]
    left, remote, right=[weights(g) for g in groups]
    means=[DOT(w,y) for w in (left,remote,right)]
    tl,trm,th=[DOT(w,days) for w in (left,remote,right)]
    birge=math.sqrt(sum(((a-means[0])/v["u_tot"])**2 for a,v in zip(y[:5],vals[:5]))/4)
    mult=[birge if name==groups[0] else 1. for name in names]
    # For the alternative error budget, expand *all* Local 1 standard components
    # together by its Birge ratio. Each weight vector is normalized within its block.
    def uncertainty(coeff):
        def component(k,mask):
            return math.fsum(a*b*v[k] for a,b,n,v in zip(coeff,mult,names,vals) if mask(n))
        terms=[a*b*v["u_stat"] for a,b,v in zip(coeff,mult,vals)]
        for clock in ("Sr1","Sr2"):
            terms.append(component("u_"+clock+"_noL",lambda n: True))
            terms.extend(component("u_"+clock+"_L",lambda n,group=g: n==group) for g in groups)
        terms.extend(component("u_grav",lambda n,group=g:n==group) for g in groups)
        return math.hypot(*terms)
    def interpolation(t):
        lam=(t-tl)/(th-tl)
        return [(1-lam)*l+lam*r for l,r in zip(left,right)]
    loc_at_r=interpolation(trm)
    contrast=[r-a for r,a in zip(remote,loc_at_r)]
    assert abs(sum(contrast))<1e-14 and abs(DOT(contrast,days))<1e-12
    curv=-DOT(contrast,[t*t for t in days])/2
    assert curv>0
    unit_u=C**2*SCALE
    printed=CFG["printed"]
    ygeo=printed["U_geodesy"]/unit_u
    ugeo=printed["u_geodesy"]/unit_u
    forecast=ygeo+DOT(loc_at_r,y)
    det=means[1]-forecast
    daily_errors=[y[i]-DOT(interpolation(days[i]),y)-ygeo for i in range(5,10)]
    assert math.isclose(sum(w*d for w,d in zip(remote[5:10],daily_errors)),det,abs_tol=1e-11)
    clock_u=uncertainty(contrast)
    covariance_free=sum(abs(a)*b*v["u_tot"] for a,b,v in zip(contrast,mult,vals))
    # Q observed at the upper site is reduced. Use changes directly to avoid
    # subtracting two nearly equal 3 GHz numbers or two thermal probabilities.
    delta=printed["U_geodesy"]/C**2
    old={k:json.loads((HERE / p).read_bytes()) for k,p in CFG["links"].items()}
    gap=old["source"]["gap_steps"]
    cell=old["clock_example"]["physical_scale_example"]["energy_cell_frequency_hz"]
    assert (gap,cell)==(3,1e9)
    table=old["balanced_table"]["endpoint_analyses"]["match_old_heat"]["balanced_source_heat"]
    assert all(abs(v-w/504)<1e-9 for v,w in zip(table,(125,315,64)))
    odds=64/125
    assert math.isclose(old["source_result"]["old_hot_within_group"],odds/(1+odds))
    f=gap*cell
    down=f*delta
    up=-down/(1+delta)
    x=-math.log(odds)
    dlog=-x*delta
    change_odds=odds*math.expm1(dlog)
    p0=odds/(1+odds)
    dp=change_odds/((1+odds)*(1+odds+change_odds))
    assert dp<0 and abs(dp/(p0*(1-p0)*dlog)-1)<1e-12
    constant_w=[1/(v["u_tot"]*b)**2 if n!="Remote" else 0 for b,n,v in zip(mult,names,vals)]
    constant_w=[w/sum(constant_w) for w in constant_w]
    independent_sigma=math.hypot(printed["u_clock"],printed["u_geodesy"])
    def strip(value):
        if isinstance(value,float): return float(format(value,".10g"))
        if isinstance(value,list): return [strip(x) for x in value]
        if isinstance(value,dict): return {k:strip(v) for k,v in value.items()}
        return value
    return strip({
        "source":{"rows_each":5,"accepted_seconds_each_campaign":
              [sum(n for name,n in DATA["accepted_second_counts"].items() if key in name)
                     for key in ("local1","remote","local2")],"daily_unit":SCALE},
        "published":{"clock_minus_geodesy_m2_s2":printed["U_clock"]-printed["U_geodesy"],
               "z_if_independent":(printed["U_clock"]-printed["U_geodesy"])/independent_sigma,
               "rounded_csv_constant_offset_U_m2_s2":(means[1]-DOT(constant_w,y))*unit_u,
               "rounded_csv_constant_local_in_daily_units":DOT(constant_w,y)},
        "independent_affine_daily_test":{"means_local_before_remote_local_after_in_daily_units":means,
               "effective_day_after_2018_08_15":[tl,trm,th],"local1_birge":birge,
               "right_local_weight_at_remote":(trm-tl)/(th-tl),"geo_predicted_remote_in_daily_units":forecast,
               "observed_remote_in_daily_units":means[1],"observed_minus_prediction_in_daily_units":det,
               "remote_residuals_5_days_in_daily_units":daily_errors,
               "inferred_U_m2_s2":DOT(contrast,y)*unit_u,"clock_only_standard_uncertainty_m2_s2":clock_u*unit_u,
               "residual_m2_s2":det*unit_u,"combined_standard_uncertainty_m2_s2":math.hypot(clock_u,ugeo)*unit_u,
               "z_with_declared_covariance":det/math.hypot(clock_u,ugeo),
               "all_correlation_worst_standard_uncertainty_m2_s2":covariance_free*unit_u+printed["u_geodesy"],
               "curvature_multiplier_days_squared":curv,
               "quadratic_clock_curvature_abs_to_mimic_residual_per_day2":abs(det*SCALE/curv),
               "example_transfer_bias_1e_minus_16_m2_s2":C**2*1e-16},
        "spatial_transfer":{"geodetic_fraction":delta,"Sr_shift_Hz":printed["Sr_reference_Hz"]*delta,
               "geom_standard_fraction":printed["u_geodesy"]/C**2,
               "clock_standard_fraction":printed["u_clock"]/C**2,
               "three_cell_downlink_gain_Hz":down,"three_cell_uplink_change_Hz":up,
               "line_geodetic_standard_Hz":f*printed["u_geodesy"]/C**2,
               "one_radian_phase_time_s":1/(2*math.pi*down),
               "h_times_three_cell_downlink_gain_J":old["clock_example"]["physical_scale_example"]["h_SI"]*down},
        "thermal_specific_model":{"odds_at_low_station":odds,"p_at_low_station":p0,
               "common_equilibrium_equal_local_gaps_change_log_odds":dlog,
               "common_equilibrium_equal_local_gaps_change_p":dp,
               "same_local_temperature_equal_local_gaps_change_p":0,
               "ideal_sample_count_for_1se_if_low_p_known":p0*(1-p0)/dp**2,
               "old_active_balanced_plus_none_minus":table}})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--ptb-archive",type=Path,help="Also authenticate the original published data ZIP.")
    args=ap.parse_args()
    if args.ptb_archive: archive_check(args.ptb_archive.read_bytes())
    result=json.dumps(solve(),ensure_ascii=False,indent=2)+"\n"
    target=HERE/"results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=result: raise SystemExit("2236 result mismatch")
    else:
        target.write_bytes(result.encode("utf-8"))
    print("2236 verified",hashlib.sha256(result.encode("utf-8")).hexdigest()[:12])
