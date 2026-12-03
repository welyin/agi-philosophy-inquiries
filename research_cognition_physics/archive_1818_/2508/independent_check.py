"""Test the author's on-chip absorbed-power normalisation in the held-back line core."""
import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
REFERENCES = {"author_3a.xlsx":"869d4a7537f56af7914b9d401d7407a6",
              "author_4.xlsx":"82c611fa0d449788f3c0d757bf12addd"}


def workbook(name):
    source = HERE / name
    assert hashlib.md5(source.read_bytes()).hexdigest() == REFERENCES[name]
    with ZipFile(source) as zipped:
        strings = ["".join(item.itertext()) for item in ElementTree.fromstring(zipped.read("xl/sharedStrings.xml"))]
        root = ElementTree.fromstring(zipped.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in root.findall(".//{*}row"):
        cells = [c for c in row if c.find("{*}v") is not None]
        if cells and cells[0].get("t") != "s":
            rows.append([float(c.findtext("{*}v")) for c in cells])
    return strings,np.array(rows)


def fit_line(x,y):
    # x in MHz relative to the nominal resonance, y in fW. Leave the core out.
    p = np.array([0.,max(y)-min(y),0.,10.])
    for _ in range(80):
        baseline, amplitude, centre, width = p
        u = x-centre
        line = 1/(1+4*u*u/width**2)
        jac = np.column_stack((np.ones_like(x),line,8*amplitude*u*line**2/width**2,
                               8*amplitude*u*u*line**2/width**3))
        residual = y-baseline-amplitude*line
        step = np.linalg.lstsq(jac,residual,rcond=None)[0]
        p += step
        if max(abs(step))<1e-9:
            break
    assert p[1] > 0 and 1<p[3]<30 and abs(p[2])<3
    return p


def zero_internal_loss_fit(x,y):
    factor = 1/1681+1/1716
    def cost(centre):
        width = (7026+centre)*factor
        shape = 1/(1+4*(x-centre)**2/width**2)
        design = np.column_stack((np.ones(len(x)),shape))
        baseline,amp = np.linalg.lstsq(design,y,rcond=None)[0]
        loss = np.sum((y-baseline-amp*shape)**2)
        return loss,baseline,amp,centre,width
    # A reproducible grid at 1 kHz resolution inside the already specified window.
    return min(cost(c) for c in np.linspace(-3.,3.,6001))[1:]


def energy_checks(x,y,inputs,guard,constrain=False):
    select = np.abs(x)>guard
    core = np.abs(x)<=1.
    rows = []
    for column,pin in enumerate(inputs):
        baseline,amp,centre,width = fit_line(x[select],y[select,column])
        if constrain and width < (7026+centre)*(1/1681+1/1716):
            baseline,amp,centre,width = zero_internal_loss_fit(x[select],y[select,column])
        f0 = 7026+centre
        gf,gb = f0/1681, f0/1716
        response = np.mean(.5*gf*gb/((x[core]-centre)**2+width**2/4))
        actual = np.mean(y[core,column])-baseline
        given = pin*response
        rows.append({"drive_fW":pin,"offset_MHz":centre,"FWHM_MHz":width,
                     "fitted_sideband_baseline_fW":baseline,"observed_core_net_fW":actual,
                     "geometry_and_label_prediction_fW":given,"inferred_internal_linewidth_MHz":width-gf-gb,"absolute_gain":actual/given})
    calibration = rows[0]["absolute_gain"]
    for row in rows:
        estimate = calibration*row["geometry_and_label_prediction_fW"]
        row["core_predicted_after_first_drive_calibration_fW"] = estimate
        row["observed_over_transferred_prediction"] = row["observed_core_net_fW"]/estimate
    return rows


def evaluate():
    cols,t = workbook("author_3a.xlsx")
    hdr,fig4 = workbook("author_4.xlsx")
    db = [-110.9,-107.4,-104.2]
    assert all(str(x) in c for x,c in zip(db,cols[1:])) and "Normalized" in hdr[1]
    np.testing.assert_array_equal(t[:,0],fig4[:,0])
    # Quantify data reuse between figure 4 and figure 3a.
    y = t[:,1:]*1e15
    scale = y[:,0]@fig4[:,1]/(fig4[:,1]@fig4[:,1])
    duplicated = np.max(abs(y[:,0]-scale*fig4[:,1]))
    assert duplicated<1e-12
    x = t[:,0]*1e-6-7026.
    inputs = 1e12 * 10**(np.array(db)/10)
    core = abs(x)<=1.
    assert core.sum()==9 and len(t)==601
    results = {str(g):energy_checks(x,y,inputs,g) for g in (3.,5.)}
    results["5.0_nominal_passivity"] = energy_checks(x,y,inputs,5.,constrain=True)
    return {"file_integrity_md5":REFERENCES,"drive_dBm":db,"quality_f_b":[1681,1716],
            "rows":len(t),"same_bins_in_core":int(core.sum()),"fig4_empirical_low_trace_scale_fW":scale,
            "fig4_max_discrepancy_fW":duplicated,"width_guards_MHz":results}


def tidy(obj):
    if isinstance(obj,dict):
        return {key:tidy(v) for key,v in obj.items()}
    if isinstance(obj,list):
        return [tidy(x) for x in obj]
    if isinstance(obj,(float,np.floating)):
        return round(float(obj),7)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    data = (json.dumps(tidy(evaluate()),indent=2)+"\n").encode()
    out = HERE/"independent_results.json"
    if check:
        assert out.read_bytes()==data
    else:
        out.write_bytes(data)
    print("2508 independent",hashlib.sha256(data).hexdigest()[:12])
