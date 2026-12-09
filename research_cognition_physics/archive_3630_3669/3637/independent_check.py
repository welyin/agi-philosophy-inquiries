"""Shared-gain interval tests and sharp 45-degree polarization bounds from published cells."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = ("x", "y", "plus", "minus")


def read_workbook(path, cfg):
    """Verify typed data against the publisher file, including the omitted final labels."""
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg["source"]["sha256"]
    ns = {"w": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as book:
        sheets = ElementTree.fromstring(book.read("xl/workbook.xml"))
        sheetnames = [entry.get("name") for entry in sheets.findall(".//w:sheet", ns)]
        assert sheetnames[2] == "fig. S1" and sheetnames[4] == "fig. S3"
        for name in LABELS:
            is_linear = name in ("x", "y")
            part = "sheet5.xml" if is_linear else "sheet3.xml"
            table = ElementTree.fromstring(book.read("xl/worksheets/" + part))
            cells = {cell.get("r"): cell.findtext("w:v", namespaces=ns)
                     for cell in table.findall(".//w:c", ns)}
            port = cfg["exact_frequency_comparison"][name]
            start = ord("C" if is_linear else "B")
            for j, frequency in enumerate(cfg["frequency_hz"]):
                col = chr(start+j)
                assert float(cells[col+"3"]) == frequency
                for row, key in zip(port["rows"], ("rate_hz", "width_hz")):
                    assert abs(float(cells[col+str(row)])-port[key][j]) < 5.1e-9
            assert float(cells[chr(start+19)+"3"]) == 20000


def gain_range(sample, w):
    rates, widths = sample
    linear, circ = sum(rates[:2]), sum(rates[2:])
    sl, sc = sum(widths[:2]), sum(widths[2:])
    # g (linear - w sl) <= circ + w sc; -g(linear + w sl) <= -circ + w sc.
    low, high = 0., math.inf
    for coeff, limit in ((linear-w*sl,circ+w*sc),(-linear-w*sl,-circ+w*sc)):
        if coeff > 0:
            high = min(high,limit/coeff)
        elif coeff < 0:
            low = max(low,limit/coeff)
        elif limit < 0:
            return math.inf, -math.inf
    return low, high


def all_gain(samples, w):
    bounds = [gain_range(sample,w) for sample in samples]
    return max(pair[0] for pair in bounds), min(pair[1] for pair in bounds)


def real_roots(coefficients):
    trimmed = np.trim_zeros(np.asarray(coefficients,dtype=float),trim="f")
    return [x.real for x in np.roots(trimmed) if abs(x.imag)<2e-7] if len(trimmed)>1 else []


def diag_distance(s, lower, upper):
    # Lowest |x-s| attainable at x+y=2s with x,y in separate measured intervals.
    return max((0.,0.), (-1.,max(lower)), (1.,-min(upper)), key=lambda p:p[0]*s+p[1])


def allowed_diagonal(sample, width=1.):
    measured, errors = sample
    lower = np.maximum(0, measured-width*errors)
    upper = measured+width*errors
    if np.any(lower>upper):
        return None
    start = max(sum(lower[:2]),sum(lower[2:]))/2
    end = min(sum(upper[:2]),sum(upper[2:]))/2
    if start>end:
        return None
    cuts = {start,end}
    for i in (0,2):
        a = max(lower[i:i+2])
        b = min(upper[i:i+2])
        cuts.update(x for x in [a,b,(a+b)/2] if start<x<end)
    candidates = set(cuts)
    cuts = sorted(cuts)
    for left,right in zip(cuts[:-1],cuts[1:]):
        mid = (left+right)/2
        a,b = diag_distance(mid,lower[:2],upper[:2])
        c,d = diag_distance(mid,lower[2:],upper[2:])
        A,B,C = 1-a*a-c*c, -2*(a*b+c*d), -b*b-d*d
        # Radicand zeros and stationary points of s +/- sqrt(A s²+B s+C).
        extra = real_roots([A,B,C])+real_roots([4*A*(1-A),4*B*(1-A),4*C-B*B])
        candidates.update(x for x in extra if left<x<right)
    allowed = []
    for s in candidates:
        def radius(i):
            a,b=diag_distance(s,lower[i:i+2],upper[i:i+2])
            return a*s+b
        rad = s*s-radius(0)**2-radius(2)**2
        if rad >= -1e-12:
            delta=math.sqrt(max(0,rad))
            allowed.append((s-delta,s+delta))
    return [min(a for a,b in allowed),max(b for a,b in allowed)] if allowed else None


def compute(cfg):
    frequencies=cfg["frequency_hz"]
    ports=cfg["exact_frequency_comparison"]
    samples=[tuple(np.array([ports[k][field][i] for k in LABELS]) for field in ("rate_hz","width_hz"))
             for i in range(len(frequencies))]
    one=[gain_range(row,1) for row in samples]
    endpoints=sorted({g for pair in one for g in pair if math.isfinite(g) and g>0})
    coverage=max(sum(a<=g<=b for a,b in one) for g in endpoints)
    best_at_unit=[f for f,(a,b) in zip(frequencies,one) if a<=1<=b]
    assert len(best_at_unit)==coverage
    low,high=0.,4.
    for _ in range(80):
        mid=(low+high)/2
        lo,hi=all_gain(samples,mid)
        if max(0.,lo)<=hi and hi>0:
            high=mid
        else:
            low=mid
    optimum=sum(all_gain(samples,high))/2
    worst_sign=max((max(0,-value)/err,f,k) for f,(r,e) in zip(frequencies,samples)
                   for k,value,err in zip(LABELS,r,e))
    frequency_ranges={str(f):allowed_diagonal(row) for f,row in zip(frequencies,samples)}
    # 1000-Hz explicit witness pair with identical four in-box rates and two distinct readouts.
    i=frequencies.index(1000)
    x,y,plus,minus=samples[i][0]
    s=(x+y)/2
    # Keep the measured plus; adjust the minus (larger quoted width) to satisfy trace.
    minus=x+y-plus
    assert abs(minus-samples[i][0][3])<=samples[i][1][3]
    b=(plus-minus)/2
    amp=math.sqrt(x*y-b*b)
    return dict(one_width_gain_400=list(one[frequencies.index(400)]),
                one_width_gain_1000=list(one[frequencies.index(1000)]),
                one_width_max_covered_bins=int(coverage),unit_gain_exclusions=[f for f in frequencies if f not in best_at_unit],
                minimum_common_width_for_trace_only=high,corresponding_gain=optimum,
                two_width_common_gain=list(all_gain(samples,2.)),
                min_width_for_nonnegative_reported_rates=worst_sign[0],
                offending_frequency_hz=worst_sign[1],offending_port=worst_sign[2],
                one_width_45_degree_at_unit_gain_hz=frequency_ranges,
                equal_four_rate_realizations_1000_hz=dict(x=x,y=y,plus=plus,minus=minus,
                    diagonal_45_rates=[s-amp,s+amp]))


def compare(actual,stored):
    if isinstance(actual,dict):
        assert actual.keys()==stored.keys()
        for k in actual:
            compare(actual[k],stored[k])
    elif actual is None or isinstance(actual,str):
        assert actual==stored
    else:
        np.testing.assert_allclose(actual,stored,rtol=1e-8,atol=3e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--workbook",type=Path)
    args=parser.parse_args()
    inputs=json.loads((HERE/"inputs.json").read_bytes())
    if args.workbook:
        read_workbook(args.workbook,inputs)
    result=compute(inputs)
    target=HERE/"independent_results.json"
    if args.check:
        compare(result,json.loads(target.read_bytes()))
        print("3637 independent OK")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
