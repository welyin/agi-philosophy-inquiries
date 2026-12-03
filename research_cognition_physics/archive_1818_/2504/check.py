"""Measure two pull-angle readouts and construct compatible same/opposite event laws."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def read_blocks():
    packed = (HERE/SETTINGS["reference_file"]).read_bytes()
    assert hashlib.sha256(packed).hexdigest() == SETTINGS["sha256"]
    data = gzip.decompress(packed).decode("utf-8")
    return {int(name): block for name, block in re.findall(
        r"BEGIN YODA_ESTIMATE[12]D_V3 /REF/ATLAS_2015_I1376945/d(\d+)-x01-y01\n(.*?)\nEND YODA_", data, re.S)}


def spectrum(block):
    edges = np.array(json.loads(re.search(r"Edges\(A1\): (\[.*?\])", block).group(1)))
    rows = []
    for line in block.split("# value")[1].splitlines()[1:]:
        cols = line.split()
        if cols and cols[0] != "nan":
            rows.append([float(x) for x in cols])
    data = np.array(rows)
    assert data.shape == (len(edges)-1,3)
    np.testing.assert_allclose(-data[:,1], data[:,2])
    return edges, data[:,0], data[:,2]


def binary_joint(a,b,disagreement):
    same_near = (a+b-disagreement)/2
    joint = np.array([[same_near, a-same_near],[b-same_near,1-a-b+same_near]])
    np.testing.assert_allclose(joint.sum(axis=1), [a,1-a])
    np.testing.assert_allclose(joint.sum(axis=0), [b,1-b])
    assert min(joint.ravel()) >= -1e-12
    return joint


def correlations(block):
    # Rivet stores the 28 supplied upper-triangle coefficients on a sparse 2D grid.
    lines = block.split("# value")[1].splitlines()[1:]
    coefficients = [float(line.split()[0]) for line in lines
                    if line.split() and line.split()[0] != "nan"]
    assert len(coefficients) == 28
    matrix = np.eye(7)
    upper = np.triu_indices(7)
    matrix[upper] = coefficients
    matrix[(upper[1], upper[0])] = coefficients
    np.testing.assert_allclose(np.diag(matrix), 1)
    assert np.max(np.abs(matrix)) <= 1
    return matrix


def evaluate():
    tables = read_blocks()
    ea,ha,sa = spectrum(tables[4])
    ec,hc,sc = spectrum(tables[5])
    assert len(ha)==3 and len(hc)==4
    for first,other in ((1,4),(2,5)):
        np.testing.assert_equal(spectrum(tables[first])[1], spectrum(tables[other])[1])
    widths_a, widths_c = np.diff(ea), np.diff(ec)
    masses_a, masses_c = widths_a*ha, widths_c*hc
    ta,tc = masses_a.sum(),masses_c.sum()
    assert abs(ta-1)<1e-4 and abs(tc-1)<1e-4
    pa, pc = masses_a/ta, masses_c/tc
    # Build a common law on the union of the actual bin edges.
    points = {0.:0.,1.:1.}
    for e,c in [(ea,np.cumsum(pa)), (ec,np.cumsum(pc))]:
        points.update(zip(e[1:-1], c[:-1]))
    cuts = np.array(sorted(points))
    shared_cdf = np.array([points[t] for t in cuts])
    mass = np.diff(shared_cdf)
    assert min(mass)>0
    for e,p in [(ea,pa),(ec,pc)]:
        recovered = np.array([mass[(cuts[:-1]>=lo)&(cuts[1:]<=hi)].sum() for lo,hi in zip(e[:-1],e[1:])])
        np.testing.assert_allclose(recovered, p, atol=1e-12)
    t=SETTINGS["threshold"]
    c=pc[ec[1:]<=t].sum()
    la=pa[ea[1:]<=t].sum()
    ua=pa[ea[:-1]<t].sum()
    assert la < min(c,1-c) <= max(c,1-c) < ua
    opposite = binary_joint(1-c,c,1.)
    equal = binary_joint(c,c,0.)
    # Explicit opposite-side event coupling on the fine common intervals.
    acdf = shared_cdf.copy()
    acdf[np.where(cuts==t)[0][0]] = 1-c
    assert min(np.diff(acdf))>0
    aFine = np.diff(acdf)
    left = cuts[1:]<=t
    joint = np.outer(aFine,mass)
    joint[np.ix_(left,left)]=0
    joint[np.ix_(~left,~left)]=0
    joint[np.ix_(left,~left)] /= 1-c
    joint[np.ix_(~left,left)] /= c
    np.testing.assert_allclose(joint.sum(axis=0),mass)
    np.testing.assert_allclose(joint.sum(axis=1),aFine)
    assert abs(joint.sum()-1)<1e-12

    # The ATLAS tables below are the full within-readout covariances for the
    # enlarged uncertainty model. Their diagonal errors identify the convention.
    published = SETTINGS["atlas_aux"]
    cov_a, cov_c = [np.asarray(published[key])*1e-4 for key in ("all", "charged")]
    err_enlarged = np.concatenate([spectrum(tables[i])[2] for i in (1,2)])
    err_default = np.r_[sa,sc]
    aux_diag = np.sqrt(np.r_[np.diag(cov_a),np.diag(cov_c)])
    relative_diagonal_difference = np.abs(aux_diag/err_enlarged-1)
    assert max(relative_diagonal_difference) < .005
    corr_stat, corr_total = [correlations(tables[i]) for i in (3,6)]
    corr_differences = []
    for block, corr in ((cov_a,corr_total[:3,:3]),(cov_c,corr_total[3:,3:])):
        std = np.sqrt(block.diagonal())
        corr_differences.append(np.abs(block/np.outer(std,std)-corr).max())
    assert max(corr_differences) > .03

    # All empirical contrasts below act on the quoted densities, before renormalisation.
    rows = []
    w_ch = widths_c*(ec[1:]<=t)
    b = w_ch@hc - t
    for i,edge in enumerate(ea[1:-1],1):
        sin = math.sin(math.pi*edge)
        wa = widths_a*(ea[1:]<=edge)
        pred = edge + b*sin
        coeff = np.r_[wa,-sin*w_ch]
        sd_a = math.sqrt(wa@cov_a@wa)
        sd_c = math.sqrt(w_ch@cov_c@w_ch)
        conditional_stds = [math.sqrt((coeff*sigma)@corr_total@(coeff*sigma))
                            for sigma in (err_default,err_enlarged)]
        rows.append({"edge":edge, "actual_cumulative":wa@ha, "predicted_from_charged_hemisphere":pred,
                     "residual":wa@ha-pred,
                     "sd_interval_enlarged_known_blocks_free_cross":[abs(sd_a-abs(sin)*sd_c),sd_a+abs(sin)*sd_c],
                     "sd_if_table6_applied_to_default_or_enlarged_errors":conditional_stds,
                     "sd_upper_from_marginal_errors_any_correlations":wa@sa + abs(sin)*(w_ch@sc)})
    output={"default_quoted_density_integrals":[ta,tc], "all_bin_edges":ea, "charged_bin_edges":ec,
            "all_mass":pa,"charged_mass":pc,"independently_normalised_only_for_probability_witness":True,
            "common_edges_union":cuts, "one_shared_angular_law_masses":mass,
            "charged_near_fraction":c,"near_all_binwise_allowed_range":[la,ua],
            "sharp_same_event_opposite_hemispheres_range_from_bin_marginals":[0,1],
            "binary_joint_all_rows_charged_columns_when_same":equal,
            "binary_joint_when_opposite":opposite, "opposite_six_by_six_joint":joint,
            "correlations_statistical_table3":corr_stat,"correlations_stat_plus_sys_table6":corr_total,
            "aux_enlarged_sd":aux_diag,"table1_2_sd":err_enlarged,"table4_5_sd":err_default,
            "max_relative_aux_vs_enlarged_sd":max(relative_diagonal_difference),
            "table6_vs_aux_max_blockwise_correlation_discrepancy":corr_differences,
            "first_harmonic_diagnostic":rows}
    return output


def tidy(item):
    if isinstance(item,dict): return {k:tidy(v) for k,v in item.items()}
    if isinstance(item,(tuple,list,np.ndarray)): return [tidy(v) for v in item]
    if isinstance(item,(float,np.floating)): return round(float(item),10)
    return item


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    validate=ap.parse_args().check
    payload=(json.dumps(tidy(evaluate()), indent=2)+"\n").encode()
    file=HERE/"results.json"
    if validate:
        assert file.read_bytes()==payload
    else:
        file.write_bytes(payload)
    print("2504",hashlib.sha256(payload).hexdigest()[:12])
