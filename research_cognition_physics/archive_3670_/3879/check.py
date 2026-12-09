"""Two-source comparison on the same Virgo mirror, using native Figure 9 markers."""
import argparse
import bisect
import hashlib
import io
import json
import math
import statistics
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def extract(archive, cfg):
    import pdfplumber
    with tarfile.open(archive) as bundle:
        raw = bundle.extractfile(cfg["figure"]).read()
    assert hashlib.sha256(raw).hexdigest() == cfg["figure_sha256"]
    panels = [{k: [] for k in ("laser", "near", "far")} for _ in range(2)]
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        page = pdf.pages[0]
        assert not page.images
        for marker in page.curves:
            if not 2.9 < marker["width"] < 4.6:
                continue
            x = (marker["x0"] + marker["x1"]) / 2
            # ROOT circles use cubic control points. First endpoint lies on
            # their horizontal diameter. Triangles extend equally above/below the anchor.
            path = marker["path"]
            color = tuple(marker["stroking_color"])
            if color == (1., 0., 0.):
                label = "laser"
                y = path[0][1][1]
            elif color in ((0., 0., 0.), (.35, .83, .33)):
                label = "near" if color[0] == 0 else "far"
                y = (marker["top"] + marker["bottom"]) / 2
            else:
                continue
            p = int(x > 565)
            if abs(x - cfg["legend_x"][p]) < .01:
                continue
            panels[p][label].append((x, y))
    data = {}
    for label in panels[0]:
        amplitude, phase = [sorted(panel[label]) for panel in panels]
        assert len(amplitude) == len(phase) == {"near":22, "far":3, "laser":16}[label]
        data[label] = []
        for (xa, ya), (xp, yp) in zip(amplitude, phase):
            assert abs(xp - xa - cfg["panel_separation"]) < .002
            freq = 10 * 10**((xa-cfg["x10"])/(cfg["x100"]-cfg["x10"]))
            ratio = 1 + (cfg["y_amp_1"] - ya)/cfg["dy_amp_per_unit"]
            angle = (cfg["y_phase_0"] - yp)/cfg["dy_phase_per_rad"]
            data[label].append([round(freq,4), round(ratio,7), round(angle,7)])
    return data


def compare_curves(cfg):
    data = cfg["observed_frequency_Hz_ratio_phase_rad"]
    laser = data["laser"]
    freqs = [row[0] for row in laser]
    rows = []
    for arm in ("near", "far"):
        for f, amp, phase in data[arm]:
            i = bisect.bisect_left(freqs, f)
            if not 0 < i < len(freqs):
                continue
            fa, aa, pa = laser[i-1]
            fb, ab, pb = laser[i]
            t = math.log(f/fa) / math.log(fb/fa)
            ref = aa + (ab-aa)*t
            phi = pa + (pb-pa)*t
            rows.append(dict(arm=arm, f=f, amplitude=amp, phase=phase, bracket=[fa,fb],
                             pcal=ref, phase_ref=phi, ncal_over_pcal=amp/ref,
                             phase_offset=phase-phi))
    near = [r for r in rows if r["arm"]=="near"]
    base = min(near, key=lambda r:abs(r["f"]-cfg["calibration_Hz"]))
    for r in rows:
        r["predicted_amp"] = base["ncal_over_pcal"] * r["pcal"]
        r["amp_error_percent_pred_minus_data"] = 100*(r["predicted_amp"]/r["amplitude"]-1)
        r["phase_error_mrad_pred_minus_data"] = 1000*(r["phase_ref"]+base["phase_offset"]-r["phase"])
    hold = [r for r in near if r is not base]
    far = [r for r in rows if r["arm"]=="far"]
    rms = lambda rs,key: math.sqrt(statistics.mean(r[key]**2 for r in rs))
    summary = {name: {"n":len(rs),"rms_percent":rms(rs,"amp_error_percent_pred_minus_data"),
                      "max_abs_percent":max(abs(r["amp_error_percent_pred_minus_data"]) for r in rs),
                      "phase_rms_mrad":rms(rs,"phase_error_mrad_pred_minus_data")}
               for name,rs in [("near_holdout",hold),("far_after_position_correction",far)]}
    selection=min(hold,key=lambda r:abs(r["f"]-cfg["holdout_Hz"]))
    return dict(calibration=base,nearest_requested_holdout=selection,summary=summary,
                compared=rows,unbracketed={arm:[r[0] for r in data[arm]
                if not freqs[0]<r[0]<freqs[-1]] for arm in ("near","far")})


def mechanics(cfg):
    pars = cfg["optical_compliance"]
    force_per_watt = 2*math.cos(math.radians(pars["theta_deg"]))/pars["c_m_s"]
    elastic = pars["north_strain_per_watt"]*pars["arm_m"]/force_per_watt
    m = pars["mirror_kg"]
    def correction(freq):
        return elastic*m*(2*math.pi*freq)**2
    a,b = cfg["calibration_Hz"],cfg["holdout_Hz"]
    # Three observable directions: rigid translation, tilt and an internal shape.
    source = [1.,0.,0.]
    surface = [[1.,-1.,1.],[1.,1.,1.]]
    def dot(p,q):
        return sum(u*v for u,v in zip(p,q))
    hidden = [-1.,0.,1.]
    assert all(abs(dot(hidden,v)) < 1e-14 for v in surface)
    assert abs(dot(hidden,source)) == 1
    return dict(effective_surface_compliance_m_per_N=elastic,
                estimated_fraction_at_Hz={str(f):correction(f) for f in [a,b]},
                factor_gravity_over_laser_55_over_35_for_rigid_body_gravity_only=(1-correction(a))/(1-correction(b)),
                illustrative_three_modes={"ncal":source,"two_laser_force_profiles":surface,"blind_readout_correction":hidden})


def calc(cfg):
    return {"retrospective":compare_curves(cfg),"conditional":mechanics(cfg)}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source:
        assert extract(args.source,cfg)==cfg["observed_frequency_Hz_ratio_phase_rad"]
    result=calc(cfg)
    destination=HERE/"results.json"
    if args.check:
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:check(a[k],b[k])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for x,y in zip(a,b):check(x,y)
            elif isinstance(a,float):
                assert math.isclose(a,b,rel_tol=2e-11,abs_tol=1e-12),(a,b)
            else:assert a==b
        check(result,json.loads(destination.read_text(encoding="utf8")))
        print("3879: same-mirror optical/gravitational source holdouts and mechanical span checked")
    else:
        destination.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
