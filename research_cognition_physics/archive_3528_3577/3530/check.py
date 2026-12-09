"""Parkes 18-year DE440 spline-chain angular contrasts. No pairwise factorization."""
import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import zlib

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def source_arrays(directory):
    for name, digest in CONFIG["source_hashes_SHA256"].items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
    names = (directory / CONFIG["parameters_file"]).read_text().splitlines()
    array = np.load(directory / CONFIG["chain_file"], allow_pickle=False)
    ix = [names.index(p) for p in CONFIG["columns"]]
    assert array.shape == (7206,272)
    assert np.all(np.rint(array[:, names.index("nmodel")]) == 0)
    return np.rint(array[:, ix]*CONFIG["scale"]).astype("<i4")


def projector(columns, template, normalization):
    basis = np.column_stack(columns)
    w = template - basis @ np.linalg.lstsq(basis,template,rcond=None)[0]
    w /= w @ normalization
    assert np.max(abs(w @ basis)) < 1e-11
    return w


def describe(a):
    qt = np.quantile(a,[.025,.16,.5,.84,.975])
    return {"central_95_and_68":qt,"fraction_above_zero":np.mean(a>0),
            "quarter_medians": [np.median(s) for s in np.array_split(a,4)]}


def geometry(deg):
    mu = np.cos(np.radians(deg))
    x = (1-mu)/2
    hd = .5-x/4+1.5*x*np.log(x)
    p2 = (3*mu**2-1)/2
    aff = [np.ones(len(mu)), mu]
    return hd,p2,{"affine_null":projector(aff,hd,hd),
                  "quadrupole":projector(aff,p2,hd),
                  "above_quadrupole":projector(aff+[p2],hd,hd)}


def summary(samples, knots):
    hd, p2, weights = geometry(knots)
    measure = {name:samples@w for name,w in weights.items()}
    output = {name:dict(weights=w,hd_response=hd@w,
                        pure_P2_response=p2@w,**describe(measure[name]))
              for name,w in weights.items()}
    output["common_amplitude_difference"] = describe(measure["above_quadrupole"]-measure["quadrupole"])
    output["knot_correlation_matrix"] = np.corrcoef(samples.T)
    return output


def finite_array(knots, samples, weights):
    directions = np.array(list(CONFIG["array_positions"].values()))
    assert len(directions) == 30 and np.max(abs(np.linalg.norm(directions,axis=1)-1))<1e-12
    mu = np.clip(directions@directions.T,-1,1)
    i,j = np.triu_indices(len(directions),1)
    x = (1-mu[i,j])/2
    grid = (1-np.cos(np.radians(knots)))/2
    def spline_basis(t):
        return np.column_stack([t**k for k in range(4)]+[np.maximum(t-y,0)**3 for y in grid[2:-2]])
    table = spline_basis(x) @ np.linalg.inv(spline_basis(grid))
    assert np.max(abs(table@grid-x)) < 1e-11
    def positive(rows):
        mask = []
        for block in np.array_split(rows, (len(rows)+255)//256):
            a = np.broadcast_to(np.eye(len(directions)),(len(block),len(directions),len(directions))).copy()
            a[:,i,j] = a[:,j,i] = block@table.T
            mask.extend(np.linalg.eigvalsh(a)[:,0] > 0)
        return np.array(mask)
    kept = positive(samples)
    rng = np.random.default_rng(CONFIG["geometry_prior_seed"])
    prior = rng.uniform(-.9,.9,size=(CONFIG["geometry_prior_samples"],len(knots)))
    simulated = positive(prior)
    def counts(rows, select):
        return {"total_draws":len(rows),"passed":int(sum(select)),
                "positive_contrast_counts":{k:int(sum((rows[select]@w)>0)) for k,w in weights.items()}}
    return {"distinct_pairs":len(x), "separation_range_degrees":np.degrees(np.arccos([max(mu[i,j]),min(mu[i,j])])),
            "joint_chain":counts(samples,kept),"independent_cube_geometry_only":counts(prior,simulated)}


def run(data):
    chain = data / CONFIG["scale"]
    knots = np.array(CONFIG["knot_degrees"])
    raw = chain[:,1:]
    allknots = summary(raw,knots)
    interior = summary(raw[:,1:-1],knots[1:-1])
    hd,p2,ws = geometry(knots)
    p2fac = 1/(ws["quadrupole"]@p2)
    # Isotropic stochastic spin-l angular readouts local to the receiver.
    c = np.cos(np.radians(knots))
    previous = np.ones(c.size)
    curr = c.copy()
    acc = np.zeros(c.size)
    alternatives = []
    for ell in range(2,17):
        following = ((2*ell-1)*c*curr-(ell-1)*previous)/ell
        power = 1.5*(2*ell+1)/((ell-1)*ell*(ell+1)*(ell+2))
        acc += power*following
        previous,curr = curr,following
        if ell in (2,3,4,8,16):
            budget = 1.5/(ell*(ell+2))
            assert max(abs(acc-hd)) <= budget+1e-10
            alternatives.append({"max_multipole":ell,"independent_real_drives":(ell+1)**2-4,
                         "uniform_error_upper":budget, "seven_knots_max_error":max(abs(acc-hd)),
                         "higher_contrast":ws["above_quadrupole"]@acc})
    return {"samples":len(chain), "knot_degrees":knots, "standard_HD":hd,
            "log10_common_amplitude":np.quantile(chain[:,0],[.16,.5,.84]),
            "full":allknots, "five_interior":interior,
            "array_covariance_check":finite_array(knots,raw,ws),
            "pure_quadrupole_scale_matching_quadrupole":p2fac,
            "finite_local_angular_drives":alternatives,
            "sanity": {"all_positive_affine_null_count":int(np.sum(raw@ws["affine_null"]>0)),
              "max_coordinate_roundoff_error":.5/CONFIG["scale"],
              "full_contrast_roundoff_bound":{s:np.sum(abs(w))*.5/CONFIG["scale"] for s,w in ws.items()},
              "one_AU_phase_at_10_nHz":2*math.pi*1e-8*499.0048}}


def canonical(obj):
    if isinstance(obj,dict):
        return {k:canonical(v) for k,v in obj.items()}
    if isinstance(obj,(list,np.ndarray)):
        return [canonical(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return 0. if abs(obj)<5e-11 else float(format(obj,".9g"))
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-dir",type=Path)
    args = parser.parse_args()
    payload = zlib.decompress(base64.b64decode(CONFIG["data_zlib_base64"]))
    assert hashlib.sha256(payload).hexdigest()==CONFIG["payload_SHA256"]
    data = np.frombuffer(payload,dtype="<i4").reshape(7206,8)
    if args.source_dir:
        assert np.array_equal(source_arrays(args.source_dir),data)
    actual = canonical(run(data))
    path = HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8"))==actual
        print("3530 OK")
    else:
        path.write_text(json.dumps(actual,indent=2)+"\n",encoding="utf-8")
