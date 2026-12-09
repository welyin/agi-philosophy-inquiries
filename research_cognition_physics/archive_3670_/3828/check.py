"""Replay Ikuta & Takesue's published count windows and opposite-bin coherences."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
FILES = ["41598_2017_19078_MOESM2_ESM.xls", "41598_2017_19078_MOESM3_ESM.xls"]
SHA256 = ["5b98e8977645c5645305c03e5fb93b8270b2f1da91cc4cc2a1446739f97af648",
          "a052e23714a8ba0cac691ee84622456b07f2c6d2f91325b34f698839f23fd606"]


def extract(folder):
    wheels = list(folder.glob("xlrd-2.0.2-*.whl"))
    if wheels:
        assert hashlib.sha256(wheels[0].read_bytes()).hexdigest() == (
            "ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9")
        sys.path.insert(0, str(wheels[0]))
    import xlrd

    for name, sha in zip(FILES,SHA256):
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == sha
    s = xlrd.open_workbook(str(folder/FILES[0])).sheet_by_index(0)
    assert s.nrows == 2706 and s.ncols == 12
    counts = np.zeros((4,2,2,2), dtype=np.int64)
    repeats = np.zeros((2,2,2),dtype=np.int64)
    totals = np.zeros(4,dtype=np.int64)
    for i in range(2,s.nrows):
        b2, _, bx, bt, a2, _, ax, at, *y = s.row_values(i)
        assert all(float(z).is_integer() and z >= 0 for z in y)
        totals += np.array(y,dtype=int)
        if ax==bx==2 and at==bt and at in (2,3):
            assert a2 in (0,"π/2") and b2 in (0,"π/2")
            j = (int(at)-2,int(a2!=0),int(b2!=0))
            counts[(slice(None),*j)] += np.array(y,dtype=int)
            repeats[j] += 1
    assert (repeats==4).all()
    tables = xlrd.open_workbook(str(folder/FILES[1]))
    assert tables.sheet_names() == [f"Try{i}" for i in range(4)]
    correlated = []
    for s in tables.sheets():
        assert s.nrows==38 and s.ncols==17
        rows = np.array([[s.cell_value(i+2,j+1)+1j*s.cell_value(i+22,j+1)
                          for j in range(16)] for i in range(16)])
        assert np.allclose(rows,rows.conj().T,atol=1e-12)
        assert abs(np.trace(rows)-1)<1e-10 and min(np.linalg.eigvalsh(rows))>-1e-10
        sub = rows[::5,::5]
        correlated.append(np.stack([sub.real,sub.imag],axis=-1).tolist())
    return {
        "source":"https://doi.org/10.1038/s41598-017-19078-z",
        "supplements":["https://pmc-oa-opendata.s3.amazonaws.com/PMC5770424.1/"+f for f in FILES],
        "sha256":SHA256, "count_rows":2704, "original_counts_by_trial":totals.tolist(),
        "selected_counts_trial_slot_phaseAlice_phaseBob":counts.tolist(),
        "matched_bin_matrix_trial_i_j_real_imag":correlated,
        "conditions":{"photon_nm":[1555,1547],"fibre_arm_km":[50,50],
                      "fibre_loss_dB":[11.8,11.2],"phase_step_radians":"pi/2",
                      "old_411m_path_published_one_measured_coherence":0.24},
    }


def derivative_stats(counts):
    # Independent Poisson setting blocks, within each trial/slot.
    a,b,c,d = counts.ravel().astype(float)
    den = a+d
    return {
        "cosine_projection": (a-d)/den,
        "sine_projection_with_experimental_sign": (b+c)/den-1,
        "interchanged_phase_difference_over_dc": (b-c)/den,
        "variance_cosine": 4*a*d/den**3,
        "variance_sine": (b+c)/den**2 + (b+c)**2/den**3,
        "phase_interchange_standard_error": math.sqrt((b+c)/den**2+(b-c)**2/den**3),
    }


def overlap(block,phase):
    v = np.exp(1j*np.arange(4)*phase)/2
    return float((v.conj()@block@v).real)


def optimum(block):
    # F is real trigonometric polynomial of order three.
    cs = {j:np.diagonal(block,offset=j).sum()/4 for j in range(-3,4)}
    coeff_ascending = [1j*j*cs[j] for j in range(-3,4)]
    roots = np.roots(coeff_ascending[::-1])
    candidates = [0.0] + [float(np.angle(t)) for t in roots if abs(abs(t)-1)<1e-7]
    return max(candidates,key=lambda x:overlap(block,x))


def calc(data):
    raw = np.asarray(data["selected_counts_trial_slot_phaseAlice_phaseBob"])
    parts = np.asarray(data["matched_bin_matrix_trial_i_j_real_imag"])
    blocks=parts[...,0]+1j*parts[...,1]
    rows=[]
    for trial in raw:
        train, test = [derivative_stats(x) for x in trial]
        comparisons={}
        for key,var in (("cosine_projection","variance_cosine"),
                        ("sine_projection_with_experimental_sign","variance_sine")):
            err=math.sqrt(train[var]+test[var])
            delta=test[key]-train[key]
            comparisons[key]={"train_slot_2":train[key],"holdout_slot_3":test[key],
                              "difference":delta,"counting_se":err,"difference_in_counting_se":delta/err}
        comparisons["phase_interchange_controls"]=[
            [z["interchanged_phase_difference_over_dc"],z["phase_interchange_standard_error"]]
            for z in (train,test)]
        rows.append(comparisons)
    theta0=optimum(blocks[0])
    fixed=[overlap(b,theta0) for b in blocks]
    best=[optimum(b) for b in blocks]
    # Only for the normalized example of the supplementary 411m geometry.
    c = data["conditions"]["old_411m_path_published_one_measured_coherence"]
    older=np.eye(4,dtype=complex)/4
    older[2,3]=older[3,2]=c
    t = math.acos(4*c)
    # Forecast if a *new* overlapping chain replicated the one observed coherence.
    adjacent_chain_four = (4+2*sum((4-j)*math.cos(j*t) for j in (1,2,3)))/16
    adjacent_chain_three = (3+2*sum((3-j)*math.cos(j*t) for j in (1,2)))/9
    return {"raw_phase_contrast_transfer_by_trial":rows,"state_estimate_tests":{
              "phase_train_try0_rad":theta0, "overlaps_locked_to_try0":fixed,
              "fitted_phase_per_trial_rad":best,"overlaps_after_each_trial_fit":[overlap(b,t) for b,t in zip(blocks,best)],
              "matched_bin_population_sums":[float(np.trace(b).real) for b in blocks],
              "minimum_holdout_margin_above_Schmidt_le3":min(fixed[1:])-.75,
              "rank_four_component_lower_bounds_locked_target":[max(0,4*f-3) for f in fixed],
          },"411m_counterexample":{"same_population_diagonal":[.25]*4,
              "single_off_diagonal":c,"target_F":overlap(older,0),"minimum_eigenvalue":float(np.linalg.eigvalsh(older)[0]),
              "conditional_equal_population_future_chain_four_overlap_lower":adjacent_chain_four,
              "conditional_equal_population_future_three_path_filtered_overlap_lower":adjacent_chain_three},
          "selected_window_counts_per_trial":raw.sum(axis=(1,2,3)).tolist()}


def validate(a,b):
    if isinstance(b,dict):
        assert a.keys()==b.keys()
        for k in b: validate(a[k],b[k])
    elif isinstance(b,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): validate(x,y)
    elif isinstance(b,(int,float)):
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-11),(a,b)
    else: assert a==b


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source-dir",type=Path,help="optional original XLSs, with xlrd available")
    p.add_argument("--extract",action="store_true",help="write source-derived input; requires original tables")
    p.add_argument("--check",action="store_true")
    opts=p.parse_args()
    if opts.extract:
        assert opts.source_dir and not opts.check
        (ROOT/"inputs.json").write_text(json.dumps(extract(opts.source_dir),ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    data=json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
    if opts.source_dir and not opts.extract:
        validate(extract(opts.source_dir),data)
    out=calc(data)
    if opts.check:
        validate(out,json.loads((ROOT/"results.json").read_text(encoding="utf8")))
        print("3828 main checks passed")
    else:
        (ROOT/"results.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
