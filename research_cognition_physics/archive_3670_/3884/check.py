"""Gravity states at a finite neutron mirror and a cross-material slit scan."""
import argparse
import hashlib
import importlib.util
import json
import math
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent


def source_rows(path,c):
    import pdfplumber
    assert hashlib.sha256(path.read_bytes()).hexdigest()==c["source_sha256"]
    colors={(0.,0.,0.):"NiNi",(.00784,.51,.929):"glassNi",(.89,.0118,.49):"glassglass"}
    rows={name:[] for name in colors.values()}
    sx=(c["x30"]-c["x20"])/10
    sy=(c["y0"]-c["y10"])/10
    with pdfplumber.open(path) as doc:
        pg=doc.pages[89]
        assert not pg.images
        for marker in pg.curves:
            x=(marker["x0"]+marker["x1"])/2
            y=(marker["top"]+marker["bottom"])/2
            if not (164<x<420 and 102<y<260 and abs(marker["width"]-1.18)<.02):
                continue
            color=marker["stroking_color"]
            own=[l for l in pg.lines if l["stroking_color"]==color]
            # Read the two independent error bars, including asymmetric y half-widths.
            vert=[l for l in own if abs(l["x0"]-x)<.005 and l["width"]<.01 and l["top"]<y<l["bottom"]]
            horiz=[l for l in own if abs(l["top"]-y)<.005 and l["height"]<.01 and l["x0"]<x<l["x1"]]
            assert len(vert)==len(horiz)==1,(x,y)
            rows[colors[color]].append([round(20+(x-c["x20"])/sx,6), round((c["y0"]-y)/sy,6),
                round((x-horiz[0]["x0"])/sx,6),round((horiz[0]["x1"]-x)/sx,6),
                round((vert[0]["bottom"]-y)/sy,6), round((y-vert[0]["top"])/sy,6)])
    for v in rows.values():v.sort()
    assert [len(rows[name]) for name in ["NiNi","glassNi","glassglass"]]==[12,10,11]
    return rows


def displacement(a,u):
    # At the Dirichlet root the decaying Airy solution has value 0; use its
    # derivative as local normalization, which cancels out of the matching.
    coeff=[0.,1.]
    for n in range(14):
        prev=coeff[n-1] if n else 0.
        coeff.append((prev-a*coeff[n])/((n+1)*(n+2)))
    def residual(d):
        y=sum(b*d**n for n,b in enumerate(coeff))
        yp=sum(n*b*d**(n-1) for n,b in enumerate(coeff) if n)
        return yp-math.sqrt(u-a+d)*y
    lo,hi=0.,2/math.sqrt(u-a)
    assert residual(lo)>0>residual(hi)
    for _ in range(58):
        mid=(lo+hi)/2
        if residual(mid)>0:lo=mid
        else:hi=mid
    return (lo+hi)/2


def solve(c):
    pars=json.loads((HERE/c["baseline_2141"]).read_text(encoding="utf8"))
    spec=importlib.util.spec_from_file_location("accepted_airy",HERE/c["hard_wall_solver"])
    airy=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(airy)
    roots=airy.airy_zeros(pars)
    h,m,g=[pars[k] for k in ("planck_J_s","neutron_inertial_mass_kg","corner_cube_g_m_s2")]
    hbar=h/(2*math.pi)
    z0=(hbar**2/(2*m*m*g))**(1/3)
    e0=m*g*z0
    result={}
    for material,speed in c["critical_normal_velocity_m_s"].items():
        barrier=.5*m*speed**2
        u=barrier/e0
        shifts=[displacement(a,u) for a in roots]
        contact=[1/(1+2*u*math.sqrt(u-a+d)) for a,d in zip(roots,shifts)]
        # Feynman-Hellmann check against finite differences in the step height.
        for a,prob in zip(roots,contact):
            eps=u*1e-5
            derivative=(displacement(a,u-eps)-displacement(a,u+eps))/(2*eps)
            assert math.isclose(derivative,prob,rel_tol=1e-8)
        item={"barrier_neV":barrier/c["eV_J"]*1e9,"skin_nm":hbar/(m*speed)*1e9,
              "probability_in_mirror":contact,"level_1_downshift_Hz":e0*shifts[0]/h,
              "frequency_corrections_Hz":{f"{i}-{j}":e0*(shifts[i-1]-shifts[j-1])/h
                                         for i,j in ((2,4),(1,6),(1,7),(2,9))},
              "wall_force_newton_n2":m*g*(1-contact[1])}
        if material=="glass":
            rate=2*c["eta_design_glass"]*barrier/hbar*contact[1]
            item.update(design_loss_rate_n2_s=rate,
                        design_absence_fraction_n2=-math.expm1(-rate*c["flight_length_design_m"]/c["horizontal_design_m_s"]))
        result[material]=item
    material_scan=c["height_um_rate_mHz_minus_plus_height_and_rate"]
    nref,nglass,_=c["large_gap_figure_labels_N_NiNi_glassNi_glassglass"]
    k=nglass/nref
    alt_k=c["large_gap_section435_values"][1]/nref
    pairs=[]
    for b in material_scan["glassNi"]:
        a=min(material_scan["NiNi"],key=lambda r:abs(b[0]-r[0]))
        assert abs(a[0]-b[0]) < c["max_nominal_height_gap_um"]
        expected=k*a[1]
        pairs.append({"glassNi_height_um":b[0],"NiNi_height_um":a[0],
                      "expected_mHz":expected,"actual_mHz":b[1],"excess_mHz":b[1]-expected,
                      "excess_alternate_label_mHz":b[1]-alt_k*a[1],
                      "upper_rateNiNi_times_k":k*(a[1]+a[5]),"lower_rateGlassNi":b[1]-b[4]})
    assert len({v["NiNi_height_um"] for v in pairs})==len(pairs)
    return {"finite_mirror":result,"large_to_small_gap":{"normalization":k,"alternate_normalization":alt_k,
             "pairs":pairs,"positive":sum(v["excess_mHz"]>0 for v in pairs),
             "positive_alternate":sum(v["excess_alternate_label_mHz"]>0 for v in pairs),
             "one_bar_clear_vertical_only":sum(v["lower_rateGlassNi"]>v["upper_rateNiNi_times_k"] for v in pairs),
             "mean_excess_mHz":statistics.mean(v["excess_mHz"] for v in pairs),
             "rms_mHz":math.sqrt(statistics.mean(v["excess_mHz"]**2 for v in pairs))}}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    c=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source:assert source_rows(args.source,c)==c["height_um_rate_mHz_minus_plus_height_and_rate"]
    def tidy(item):
        if isinstance(item,dict):return {k:tidy(v) for k,v in item.items()}
        if isinstance(item,list):return [tidy(v) for v in item]
        if isinstance(item,float):return float(format(item,".10g"))
        return item
    result=tidy(solve(c))
    dest=HERE/"results.json"
    if args.check:
        assert result==json.loads(dest.read_text(encoding="utf8"))
        print("3884 verified: finite wall contacts, frequency, force, loss and measured material-change holdouts")
    else:dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
