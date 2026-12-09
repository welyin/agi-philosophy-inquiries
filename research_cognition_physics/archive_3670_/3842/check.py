"""Finite spheres and signed, axially calibrated readouts. See proof.md."""
import argparse
import hashlib
import json
import math
import re
import tarfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_tables(folder, table):
    sources = (("2005.tar","SJSmullin_hepph_v2.tex","310ffaa8df0662d81f044502e6426e40237504f73045c51aa8fd830e1f58df2f","[Summary of results]"),
               ("2008.tar","frogland08prdv3.tex","cc1d499b4dcf2be4ae7b5215d4f3d8e3677a1e8e9310029a60df2c4265ed881f","Experimental limits on Yukawa forces"))
    for index,(archive,member,digest,heading) in enumerate(sources):
        with tarfile.open(folder/archive) as tar:
            raw = tar.extractfile(member).read()
        assert hashlib.sha256(raw).hexdigest() == digest
        body = raw.decode("latin1").split(heading,1)[1]
        body = body.split(r"\end{tabular}",1)[0].split(r"{\it Day~2}",1)[0]
        rows = {}
        for line in body.splitlines():
            match = re.match(r"\s*(\d+)\s*&",line)
            if match:
                rows[int(match.group(1))] = [float(v+"e"+e) for v,e in
                    re.findall(r"([\d.]+)\s*\\times\s*10\^(\d+)",line)]
        for j,lu in enumerate(table["range_um"]):
            if index == 0:
                assert rows[lu][1:] == [table["smullin_day1_full_set_mean"][j],table["smullin_day1_limit95"][j]]
            else:
                assert rows[lu][1] == table["geraci_limit95"][j]


def form_scaled(x):
    """Exp(-x) times the charge form factor for a homogeneous sphere."""
    return 1.5 * ((x - 1) + (x + 1) * math.exp(-2*x)) / x**3


def kernels(inp, lateral, height, length, angles=256):
    """First harmonics per mass and common scale, in units of 2u/z_ref^3."""
    r1 = inp["source_radius_m"]
    r2 = inp["target_radius_m"]
    ref = r1+r2+inp["example_surface_gap_m"]
    theta = np.arange(angles) * (2*math.pi/angles)
    z = height + inp["drive_peak_m"]*np.cos(theta)
    r = np.hypot(z,lateral)
    assert min(r) > r1+r2
    c2 = (z/r)**2
    s = r / length
    weight = np.sin(theta)**2 * (ref/r)**3
    form = form_scaled(r1/length)*form_scaled(r2/length)
    yuk = form*np.exp(-(r-r1-r2)/length)
    return (float(np.mean(weight*(3*c2-1))),
            float(np.mean(weight*yuk*(c2*(s*s+3*s+3) - (1+s)))))


def calc(inp, prior, prior_res):
    d = inp["design"]
    z = prior["source_radius_m"]+prior["target_radius_m"]+prior["example_surface_gap_m"]
    ref_force = prior_res[d["calibrated_force_aN_source"]]
    au = (d["gold_A"]-d["gold_Z"])/d["gold_relative_mass"]
    isotope = np.array(d["source_silicon_fractions"])
    si = ((isotope @ np.array(d["source_silicon_A"])-d["source_silicon_Z"])
          / (isotope @ np.array(d["source_silicon_relative_masses"])))
    rho_au = d["source_density_gold_kg_m3"]
    rho_si = d["source_density_silicon_kg_m3"]
    contrast = au*(rho_au*au-rho_si*si)/(rho_au-rho_si)
    mass_ratio = rho_au/rho_si
    asd = prior_res["thermal_force_asd_aN_sqrtHz"]
    table = inp["tableV"]
    rows = []
    for lu, old_mean, old_lim, lim in zip(table["range_um"],table["smullin_day1_full_set_mean"],
                                          table["smullin_day1_limit95"],table["geraci_limit95"]):
        length = lu*1e-6
        n0,y0 = kernels(prior,0,z,length)
        assert math.isclose(y0,kernels(prior,0,z,length,512)[1],rel_tol=3e-13)
        aa_lim = lim*au**2/contrast
        def delta_band(position,height,cap):
            nn,yy = kernels(prior,position,height,length)
            # Algebraically subtract before dividing: safe even for exp(-gap/lambda) << eps.
            return sorted(ref_force*a*(yy*n0-nn*y0)/(n0*(n0+a*y0)) for a in (-cap,cap))
        def material_diff(a):
            return ref_force*a*y0*(1-si/au)/(n0+a*y0)
        assert n0>max(lim,aa_lim)*y0
        diff = sorted(material_diff(a) for a in (-aa_lim,aa_lim))
        mass_curve = delta_band(d["offaxis_m"],z,lim)
        nref = 2*prior["drive_peak_m"]*prior["G_nominal"]*prior["source_mass_kg"]*prior["target_mass_kg"]/z**3*1e18
        rows.append({
            "lambda_um":lu,"old_central_over_new_limit":old_mean/lim,
            "improvement_old_limit_over_new":old_lim/lim,
            "axial_yukawa_fraction_per_alpha":y0/n0,
            "nominal_axial_extra_aN_at_stanford_limit":nref*y0*lim,
            "axially_calibrated_offaxis_residual_aN":mass_curve,
            "axially_calibrated_raised_residual_aN":delta_band(0,z+d["extra_gap_m"],lim),
            "conservative_abs_alpha_one_offaxis_residual_aN":delta_band(d["offaxis_m"],z,1),
            "ideal_grating_AuAu_BminusL_limit":aa_lim,
            "material_difference_aN_at_ideal_grating_limit":diff,
            "best_case_thermal_hours_3sigma_material":9*(asd*(1+mass_ratio)/max(map(abs,diff)))**2/3600})
    return {"q_Au":au,"q_Si":si,"q_grating_contrast_factor":contrast,"relative_gold_source_mass":mass_ratio,
            "nominal_axial_amplitude_aN":ref_force,"rows":rows}


def stable(v):
    if isinstance(v,dict):
        return {k:stable(x) for k,x in v.items()}
    if isinstance(v,list):
        return [stable(x) for x in v]
    if isinstance(v,float):
        return float(f"{v:.10g}")
    return v


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-dir",type=Path)
    args = parser.parse_args()
    inp = read(ROOT/"inputs.json")
    if args.source_dir:
        verify_tables(args.source_dir,inp["tableV"])
    result = stable(calc(inp,read(ROOT/inp["prior_gold"]),read(ROOT/inp["prior_results"])))
    dest = ROOT/"results.json"
    if args.check:
        assert result == read(dest)
        print("3842 two Stanford tables, finite spheres, normalization and material contrast checked")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
