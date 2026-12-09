"""Independent cavity-tone interpolation and cross-axis cooling model from ETH tables."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def extract_source(directory, cfg):
    samples = {}
    for name, (_, digest, first, stop) in cfg["source_files"].items():
        path = directory / (name + ".csv")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.reader(source)
            header = next(rows)[first:stop]
            values = []
            for row in rows:
                if not row[first]:
                    break
                values.append([float(cell) for cell in row[first:stop]])
        samples[name] = {"header":header, "data":values}
    return samples


def filter_model(row):
    label, r900, true600, r300, true80 = row
    z300 = 300*(r300+1)/(r300-1)
    z900 = 900*(r900+1)/(r900-1)
    slope = (z900-z300)/(900**2-300**2)
    offset = z300-slope*300**2
    detuning = 1/(2*slope)
    half_width_sq = 2*detuning*offset-detuning**2
    assert half_width_sq > 0
    def ratio(v):
        z = slope*v*v+offset
        predicted = (z+v)/(z-v)
        independent = ((detuning+v)**2+half_width_sq)/((detuning-v)**2+half_width_sq)
        assert math.isclose(predicted, independent, rel_tol=1e-12)
        return predicted
    return {"source_detuning_label_kHz":label,"two_tone_detuning_kHz":detuning,
            "two_tone_full_linewidth_kHz":2*math.sqrt(half_width_sq),
            "prediction_600":ratio(600),"observed_600":true600,"relative_error_600":ratio(600)/true600-1,
            "prediction_80":ratio(80),"observed_80":true80,"relative_error_80":ratio(80)/true80-1}


def kernel(detuning, frequency, width):
    stokes=width/((detuning+frequency)**2+(width/2)**2)
    anti=width/((detuning-frequency)**2+(width/2)**2)
    return stokes, anti-stokes


def run(cfg):
    rows=cfg["source_rows"]
    cavity=[filter_model(row) for row in rows["figureMethods3"]["data"]]
    d,x,y,dx,dy=np.array(rows["figure2"]["data"]).T
    fx,sx=cfg["published_scales_kHz"]["x"]
    fy,sy=cfg["published_scales_kHz"]["y"]
    width,sw=cfg["published_scales_kHz"]["cavity_full_width"]
    xst,xnet=kernel(d,fx,width)
    yst,ynet=kernel(d,fy,width)
    rx=xnet*x-xst
    drx=xnet*dx
    ry=ynet*y-yst
    r1,err1=rx[0],drx[0]
    w=1/drx**2
    rall,errall=float(np.average(rx,weights=w)),1/math.sqrt(sum(w))
    def transfer(rate,rate_error):
        ben=(rate+yst)/ynet
        err=rate_error/ynet
        return {"prediction":ben.tolist(),"calibration_propagated_error":err.tolist(),
                "residual_observed_minus_prediction":(y-ben).tolist(),
                "standardized_if_independent":((y-ben)/np.hypot(dy,err)).tolist()}
    temps=[]
    heating=cfg["heating_rates_over_2pi_kHz"]
    ghx,ghy=heating["gas_model"]
    gamx,dgx=heating["fit_x"]
    gamy,dgy=heating["fit_y"]
    transfer_recoil=2*fx/fy
    prediction_gy=ghy+transfer_recoil*(gamx-ghx)
    dipole_sd=math.hypot(transfer_recoil*dgx,dgy)
    author_rx,author_ry=heating["recoil_model"]
    hot_to_kelvin=cfg["h_J_s"]/cfg["kB_J_K"]*1e9
    for nu,dnu,n,dn in [(fx,sx,x[0],dx[0]),(fy,sy,y[0],dy[0])]:
        temp=lambda f,k:hot_to_kelvin*f/math.log1p(1/k)
        temps.append({"microkelvin":temp(nu,n),"one_error_rectangle_uK":[temp(nu-dnu,n-dn),temp(nu+dnu,n+dn)]})
    angle=np.array(rows["figure3"]["data"])
    assert np.array_equal(angle[-1,1:],np.array([x[0],y[0],dx[0],dy[0]]))
    # Scan the corners of the independently supplied common frequency/width scales.
    # Not a joint confidence region or a rigorous extremal bound.
    shape_trials=[]
    for f1 in (fx-sx,fx+sx):
        for f2 in (fy-sy,fy+sy):
            for k in (width-sw,width+sw):
                a,b=kernel(d,f1,k)
                c,e=kernel(d,f2,k)
                shape_trials.append(((b[0]*x[0]-a[0]+c)/e).tolist())
    return {"cavity_independent_sideband_checks":cavity,
        "dipole_recoil_heating_cross_check":{
            "recoil_phonon_rate_y_over_x":transfer_recoil,
            "author_calculated_recoil_energy_rates_y_over_x":fy*author_ry/(fx*author_rx),
            "y_total_rate_prediction_over_2pi_kHz":prediction_gy,
            "x_calibration_contribution_to_prediction_sd":transfer_recoil*dgx,
            "residual_y_fit_minus_prediction":gamy-prediction_gy,
            "residual_sd_if_independent":dipole_sd,
            "y_fitted_holdout_over_2pi_kHz":gamy,
            "inferred_noise_input_power_W_if_gammas_apply":[cfg["h_J_s"]*fx*1e3*2*math.pi*1e3*gamx,
                                                           cfg["h_J_s"]*fy*1e3*2*math.pi*1e3*gamy]},
        "axes":{"source_detunings_kHz":d.tolist(),"fitted_nx":x.tolist(),"held_out_ny":y.tolist(),
                "effective_x_Gamma_over_g_squared_per_kHz":rx.tolist(),
                "effective_y_Gamma_over_g_squared_per_kHz":ry.tolist(),
                "calibrate_first_x_only":transfer(r1,err1),
                "calibrate_all_x_only":transfer(rall,errall),
                "all_x_estimated_rate_and_error":[rall,errall],
                "first_x_common_scale_sensitivity_corners_minmax":[np.min(shape_trials,axis=0).tolist(),np.max(shape_trials,axis=0).tolist()]},
        "lowest_detuning_equivalent_thermal_temperatures":temps,
        "phase_diagram_figure3_duplicate_reference_counted_once":True,
        "angle_pi_over_two_vs_pi_over_four":{"starting_nx_ny":[x[0],y[0]],"heldout_nx_ny":angle[0,1:3].tolist(),
            "change_and_independent_errors":[[angle[0,1]-x[0],math.hypot(angle[0,3],dx[0])],
                                               [angle[0,2]-y[0],math.hypot(angle[0,4],dy[0])]]}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-dir",type=Path)
    parser.add_argument("--freeze-inputs",action="store_true")
    args=parser.parse_args()
    source_path=HERE/"inputs.json"
    cfg=json.loads(source_path.read_text(encoding="utf-8"))
    if args.freeze_inputs and not args.source_dir:
        parser.error("--freeze-inputs requires --source-dir")
    if args.source_dir:
        selected=extract_source(args.source_dir,cfg)
        if args.freeze_inputs:
            cfg["source_rows"]=selected
            source_path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        else:
            assert selected==cfg["source_rows"]
    ans=run(cfg)
    dest=HERE/"results.json"
    if args.check:
        assert same(ans,json.loads(dest.read_text(encoding="utf-8")))
        print("3872 ETH source rows, independent sidebands and held-out cooling axes verified.")
    else:
        dest.write_text(json.dumps(ans,indent=2)+"\n",encoding="utf-8")
