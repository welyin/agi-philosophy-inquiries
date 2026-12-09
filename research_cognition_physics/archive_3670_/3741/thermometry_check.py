"""Re-audit S2b zero-power inference and monotone gains using published table rows."""
import argparse
import hashlib
import itertools
import json
import math
import posixpath
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
NS={"m":"http://schemas.openxmlformats.org/spreadsheetml/2006/main","r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def check_raw(file,book):
    assert hashlib.sha256(file.read_bytes()).hexdigest()==book["source"]["sha256"]["S2"]
    with zipfile.ZipFile(file) as zip_data:
        names=ET.fromstring(zip_data.read("xl/workbook.xml"))
        rel=ET.fromstring(zip_data.read("xl/_rels/workbook.xml.rels"))
        names_to_paths={r.get('Id'):r.get('Target') for r in rel}
        for sh in names.findall("m:sheets/m:sheet",NS):
            name=sh.get("name")
            if name.startswith(("FigS2b_","FigS2c_")):
                f=names_to_paths[sh.get("{"+NS["r"]+"}id")]
                f=f.lstrip("/") if f.startswith("/") else posixpath.normpath(posixpath.join("xl",f))
                node=ET.fromstring(zip_data.read(f))
                rows=node.findall("m:sheetData/m:row",NS)
                values=[[float(cell.find("m:v",NS).text) for cell in row.findall("m:c",NS)] for row in rows[1:]]
                np.testing.assert_allclose(values,book["sheets"][name]["data"],rtol=2e-15,atol=1e-18)


def fit(data,weighted):
    x,y,err=data.T
    design=np.column_stack((np.ones(len(x)),x))
    w=1/err if weighted else np.ones_like(err)
    q,r=np.linalg.qr(design*w[:,None],mode="reduced")
    beta=np.linalg.solve(r,q.T@(w*y))
    delta=y-design@beta
    cov=np.linalg.solve(r,np.eye(2))
    cov=cov@cov.T
    if not weighted:
        cov*=np.dot(delta,delta)/(len(y)-2)
    return {"intercept_slope":beta.tolist(),"parameter_errors":np.sqrt(np.diag(cov)).tolist(),
            "reported_y_error_chi2":np.dot(delta/err,delta/err),"dof":len(y)-2,
            "normalized_residuals":(delta/err).tolist(),
            "intercept_slope_corr":cov[0,1]/math.sqrt(cov[0,0]*cov[1,1])}


def subset_scan(data,beta,weighted):
    choices=[]
    for n in range(3,len(data)+1):
        for sub in itertools.combinations(range(len(data)),n):
            coeff=fit(data[list(sub)],weighted)["intercept_slope"]
            miss=max(abs(np.asarray(coeff)-beta)/np.array([.0005,.005]))
            choices.append((miss,sub,coeff))
    val,sub,coeff=min(choices)
    return {"choices":len(choices),"number_round_to_published_centers":sum(i[0]<=1 for i in choices),
            "closest_in_last_digit_halfwidths":val,"closest_source_data_rows_1_based":[j+1 for j in sub],
            "closest_coefficients":coeff}


def intercept_range(data,width):
    x,y,s=data.T
    left,right=y-width*s,y+width*s
    lo,hi=0.,float(np.min(right))
    for i,j in itertools.permutations(range(len(x)),2):
        point=(x[j]*left[i]-x[i]*right[j])/(x[j]-x[i])
        if x[j]>x[i]:lo=max(lo,point)
        else:hi=min(hi,point)
    return [lo,hi]


def b_at_a(n,gamma):
    if n<=0:return 0.
    return 1/math.expm1(gamma*math.log1p(1/n))


def feasible(which,width,tables,gamma):
    aa,bb=(intercept_range(tab,width) for tab in tables)
    if which=="A": return aa[0]<=aa[1]
    if which=="B": return bb[0]<=bb[1]
    joint_a=[b_at_a(v,gamma) for v in aa]
    return max(joint_a[0],bb[0])<=min(joint_a[1],bb[1])


def bisect_first(predicate,lo,hi):
    assert not predicate(lo) and predicate(hi)
    for _ in range(60):
        mid=(lo+hi)/2
        if predicate(mid):hi=mid
        else:lo=mid
    return hi


def gain_range(tables,width,gamma):
    # Greedy monotonic feasibility under one-sided relaxation, B in A's log-scale.
    rows=[]
    for arm,table in zip("AB",tables):
        for x,n,s in table:
            low,high=n-width*s,n+width*s
            assert low>0
            rows.append((x,arm,-math.log1p(1/low),-math.log1p(1/high)))
    rows.sort()
    def legal(loggain,side):
        largest_low=-math.inf
        for _,arm,low,high in rows:
            if arm=="A": low,high=gamma*low,gamma*high
            else:low,high=low-loggain,high-loggain
            # An upper bound from A applied to previous B lows constrains small K, and conversely.
            if arm==("A" if side=="small" else "B"):
                if largest_low>high:return False
            else:
                largest_low=max(largest_low,low)
        return True
    a=bisect_first(lambda k:legal(k,"small"),-3.,3.)
    b=-bisect_first(lambda k:legal(-k,"large"),-3.,3.)
    return [math.exp(a),math.exp(b)]


def golden_min(func,lo,hi):
    for _ in range(75):
        u=(2*lo+hi)/3
        v=(lo+2*hi)/3
        if func(u)<func(v):hi=v
        else:lo=u
    t=(lo+hi)/2
    return t,func(t)


def summarize(book):
    sc={name:[np.array(book["sheets"][f"FigS2{name}_dev"+arm]["data"]) for arm in "AB"] for name in "bc"}
    tables=sc["b"]
    assert [len(x) for x in tables]==[6,9]
    freqs=book["frequency_GHz"]
    gamma=freqs[1]/freqs[0]
    reports=[np.array([.049,.91]),np.array([.032,.88])]
    result={}
    for arm,tab,line in zip("AB",tables,reports):
        x,n,s=tab.T
        resid=(n-line[0]-x*line[1])/s
        result[arm]={"OLS":fit(tab,False),"WLS":fit(tab,True),
                     "printed_line_chi2":float(resid@resid),
                     "subset_OLS":subset_scan(tab,line,False),"subset_WLS":subset_scan(tab,line,True),
                     "printed_normalized_residuals":resid.tolist()}
    box={}
    for w in [1,2,2.5]:
        aa,bb=[intercept_range(tab,w) for tab in tables]
        box[str(w)]={"A":aa,"B":bb,"predicted_B_from_A":[b_at_a(n,gamma) for n in aa],
                     "common_possible":bool(feasible("both",w,tables,gamma))}
    thresholds={key:bisect_first(lambda w:feasible(key,w,tables,gamma),0,4) for key in ["A","B","both"]}
    jointw=thresholds["both"]+1.e-10
    abc=intercept_range(tables[0],jointw)[0]
    bbc=b_at_a(abc,gamma)
    def slope_interval(t,n):
        x,y,s=t.T
        return [max((y-jointw*s-n)/x),min((y+jointw*s-n)/x)]
    joint=[abc,bbc]
    candidate_slopes=[np.mean(slope_interval(t,n)) for t,n in zip(tables,joint)]
    residual=[max(abs((t[:,1]-(n+m*t[:,0]))/t[:,2])) for t,n,m in zip(tables,joint,candidate_slopes)]
    assert np.max(residual)<jointw+1e-7
    temp=lambda n,ghz:1000*6.62607015e-34*ghz*1e9/(1.380649e-23*math.log1p(1/n))
    values=[result[k]["WLS"] for k in "AB"]
    def profile(n):
        bs=[n,b_at_a(n,gamma)]
        return sum(((b-row["intercept_slope"][0])/row["parameter_errors"][0])**2
                  for b,row in zip(bs,values))
    nfit,delta=golden_min(profile,0.001,0.1)
    gain={}
    for w in [0,1,2]:
        curves={k:gain_range(tab,w,gamma) for k,tab in sc.items()}
        l=max(v[0] for v in curves.values());u=min(v[1] for v in curves.values())
        gain[str(w)]={"separate":curves,"joint":[l,u],"joint_nonempty":l<=u}
    return {"exp_fits":result,"WLS_effective_T_mK":[temp(row["intercept_slope"][0],f) for row,f in zip(values,freqs)],
            "monotone_nonlinear_separate_heating_witness":{"A_B_at_zero":[0.020,b_at_a(.020,gamma)],
                "common_T_mK":temp(.020,freqs[0]),"measured_centers_increasing":
                    [bool(np.all(np.diff(np.r_[n,t[:,1]])>0)) for n,t in zip([.020,b_at_a(.020,gamma)],tables)]},
            "per_row_boxes":box,"point_box_thresholds":thresholds,
            "first_common_temperature_witness":{"n_A_B":joint,"slopes":candidate_slopes,
                        "T_mK":temp(abc,freqs[0]),"max_abs_std_residuals":residual},
            "independent_gaussian_profile_illustration":{"best_nA":nfit,"best_temperature_mK":temp(nfit,freqs[0]),
                        "delta_chi2_one_constraint":delta,
                        "common_chi2":delta+sum(row["reported_y_error_chi2"] for row in values),"common_dof":12},
            "sorted_isotonic_gains":gain}


def stable(v):
    if isinstance(v,dict):return {k:stable(i) for k,i in v.items()}
    if isinstance(v,list):return [stable(i) for i in v]
    if isinstance(v,np.integer):return int(v)
    if isinstance(v,(np.floating,float)):return float(format(v,".10g"))
    return v


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--source-xlsx",type=Path)
    args=p.parse_args()
    book=json.loads((HERE.parent/"3737"/"inputs.json").read_text(encoding="utf-8"))
    if args.source_xlsx:check_raw(args.source_xlsx,book)
    out=stable(summarize(book))
    file=HERE/"thermometry_results.json"
    if args.check:
        if out!=json.loads(file.read_text(encoding="utf-8")):raise SystemExit("3741 thermometry mismatch")
        print("3741 thermometry: OK")
    else:
        file.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
