"""Independent Pauli reconstruction and finite-sample recovery test on two named ions."""
import argparse
import hashlib
import json
import math
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
D=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
P=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]


def source(zip_path):
    with zipfile.ZipFile(zip_path) as archive:
        blocks = {}
        for label in ("GS", "ES"):
            name = f"RawData/dataRawParam_{label}_Delta_1.mat"
            raw = archive.read(name)
            assert raw[126:128] == b"IM"
            offset = 128
            variables = {}
            while offset < len(raw):
                tag, n = struct.unpack_from("<II", raw, offset)
                assert tag == 15
                blob = zlib.decompress(raw[offset+8:offset+8+n])
                offset += 8+n
                assert struct.unpack_from("<I",blob)[0] == 14
                fields = []
                part = 8
                while part < len(blob):
                    kind, length = struct.unpack_from("<II",blob,part)
                    fields.append((kind,blob[part+8:part+8+length]))
                    part += 8+(length+7)//8*8
                _,dims,nm,dat=fields
                shape=struct.unpack("<ii",dims[1])
                variables[nm[1].decode()] = np.frombuffer(dat[1],dtype={9:"<f8",2:"u1"}[dat[0]]).reshape(shape,order="F")
            values = variables["combdatasorted"]
            axes = variables["combtomohistory"]
            assert values.shape==(243,201) and axes.shape==(243,51)
            assert np.array_equal(values[:,0],np.arange(243))
            words=values[:,1:].astype(np.uint64)
            assert np.array_equal(words, values[:,1:]) and words.max()<2**51
            counts=np.zeros((2,3,3,4),dtype=int)
            for i in range(243):
                first,second=axes[i,25:27].astype(int)
                x=((words[i]>>np.uint64(25))&1).astype(int) ^ int(first%2==0)
                y=((words[i]>>np.uint64(26))&1).astype(int) ^ int(second%2==0)
                for half in range(2):
                    vals=(2*x+y)[100*half:100*(half+1)]
                    counts[half,(first-1)//2,(second-1)//2]+=np.bincount(vals,minlength=4)
            assert np.all(counts.sum(axis=-1)==2700)
            blocks[label]={"member":name,"sha256":hashlib.sha256(raw).hexdigest(),"counts":counts.tolist()}
    return blocks

def tomography(c):
    n_pair = c.sum(axis=-1)
    early = c @ np.array([1,-1,-1,1]) / n_pair
    left = (c @ np.array([1,1,-1,-1])).sum(axis=1)/n_pair.sum(axis=1)
    right = (c @ np.array([1,-1,1,-1])).sum(axis=0)/n_pair.sum(axis=0)
    coeff = np.block([[np.ones((1,1)),right[None,:]],[left[:,None],early]])
    mat = sum(coeff[i,j]*np.kron(P[i],P[j])/4 for i in range(4) for j in range(4))
    return mat,left,right


def matlog(mat):
    eig,base=np.linalg.eigh(mat)
    assert eig.min()>0, "No full-rank logarithm on the certified interval"
    return (base*np.log(eig)) @ base.conj().T


def late_matrix(bloch):
    return (P[0]+sum(x*m for x,m in zip(bloch,P[1:])))/2


def tomographic_statistics(tables,confidence=.95):
    # 2 states * (6 one-site + 9 product means); two tails for each.
    delta=1-confidence
    arrays = [tables[tag] for tag in ("GS","ES")]
    out={}
    mats={}
    radii={}
    zprod=np.kron(P[3],P[3])
    plus,minus = (np.eye(4)+zprod)/4, (np.eye(4)-zprod)/4
    for tag,c in zip(("GS","ES"),arrays):
        mat,bl,br=tomography(c)
        n=c.sum(axis=-1)
        ep=np.sqrt(2*math.log(60/delta)/n)
        el=np.sqrt(2*math.log(60/delta)/n.sum(axis=1))
        er=np.sqrt(2*math.log(60/delta)/n.sum(axis=0))
        radius=math.sqrt(3/4)*math.sqrt((ep**2).sum()+(el**2).sum()+(er**2).sum())/2
        eig = np.linalg.eigvalsh(mat)
        assert eig.min()>radius
        z=c[2,2].astype(float)
        out[tag]={"local_xyz":bl.tolist(),"other_xyz":br.tolist(),
                  "rho_eig":eig.tolist(),"rho_operator_radius":radius,
                  "rho_eigmin_lower":eig[0]-radius,"physical_ZZ_counts":z.tolist(),
                  "late_eig":np.linalg.eigvalsh(late_matrix(bl)).tolist()}
        mats[tag]=(mat,bl)
        radii[tag]=radius
    mg,bg=mats["GS"]
    me,be=mats["ES"]
    logdiff=matlog(mg)-matlog(me)
    lnlate=matlog(late_matrix(bg))-matlog(late_matrix(be))
    A=logdiff-np.kron(lnlate,P[0])
    eigA=np.linalg.eigvalsh(A)
    interval_low=np.zeros((4,4),complex)
    interval_high=np.zeros((4,4),complex)
    for sign,tag,mat in [(1,"GS",mg),(-1,"ES",me)]:
        lo=matlog(mat-radii[tag]*np.eye(4))
        hi=matlog(mat+radii[tag]*np.eye(4))
        interval_low+=sign*(lo if sign==1 else hi)
        interval_high+=sign*(hi if sign==1 else lo)
    l=float(np.trace(plus@interval_low-minus@interval_high).real)
    u=float(np.trace(plus@interval_high-minus@interval_low).real)
    value=float(np.trace((plus-minus)@logdiff).real)
    zrat=[]
    for c in arrays:
        p=c[2,2]/c[2,2].sum()
        zrat.append(.5*math.log(p[0]*p[3]/(p[1]*p[2])))
    out["fixed_ZZ_parity_challenge"]={"quantum_modular_mismatch_nat":value,
                     "joint_confidence_interval_sampling_only":[l,u],
                     "measured_ZZ_dephased_modular_mismatch_nat":zrat[0]-zrat[1]}
    out["unrestricted_modular_span_point_nat"]=float(eigA[-1]-eigA[0])
    out["early_trace_distance_point"]=sum(abs(np.linalg.eigvalsh(mg-me)))/2
    out["late_trace_distance_point"]=np.linalg.norm(bg-be)/2
    return out


def decision(tables,odds=1.5,alpha=.05):
    # One-sided four early cells at both endpoints, two-sided three late axes
    # at both endpoints: simultaneous for all t in [1,2] by linear interpolation.
    g,e=tables["GS"],tables["ES"]
    _,bg,_=tomography(g)
    _,be,_=tomography(e)
    n_zz=g[2,2].sum()
    n_axis=g.sum(axis=(1,2))[0]
    assert np.all(g.sum(axis=(1,2))==n_axis) and np.array_equal(g.sum(-1),e.sum(-1))
    j=math.log(20/alpha)
    def interp(s):
        return (2-odds)*s(1)+(odds-1)*s(2)
    dp=interp(lambda r: math.sqrt((1+r*r)*j/(2*n_zz)))
    db=interp(lambda r: math.sqrt(2*(1+r*r)*j/n_axis))
    dv=bg-odds*be
    late_upper=max(0,(1-odds+np.linalg.norm(abs(dv)+db))/2)
    late_point=max(0,(1-odds+np.linalg.norm(dv))/2)
    difference=(g[2,2]-odds*e[2,2])/n_zz
    fixed=float(difference[1])  # +,- in ion order 26,27
    margin=fixed-dp-late_upper
    return {"odds_ES_to_GS":odds,"ZZ_outcome_G_minus_t_E":difference.tolist(),
            "fixed_early_event":"+,-","early_advantage_unnormalized":fixed,
            "late_Helstrom_advantage_point_unnormalized":late_point,
            "early_radius":dp,"late_each_Bloch_difference_radius":db,
            "late_Helstrom_upper_unnormalized":late_upper,"gap_lower_unnormalized":margin,
            "whole_trial_success_gap_lower":margin/(1+odds),
            "worst_recovery_trace_error_lower":max(0.,margin)/(1+odds),
            "example_common_early_probability_and_Bloch_bias_limit":
                  max(0.,margin)/((1+odds)*(1+math.sqrt(3)/2))}


def calculate():
    parts={k:np.asarray(s["counts"]) for k,s in D["data_by_prep"].items()}
    data={k:x.sum(axis=0) for k,x in parts.items()}
    stats=tomographic_statistics(data)
    trial=decision(data)
    assert trial["gap_lower_unnormalized"]>0
    return {"sampling_assumption":"independent, stable preparations and calibrated local axes",
            "tomography_95pct_separate_family":stats,
            "classification_95pct_separate_family":trial,
            "joint_both_families_by_half_alpha":{
                "min_eigenvalue_lower":[tomographic_statistics(data,.975)[t]["rho_eigmin_lower"]
                                         for t in ("GS","ES")],
                "recovery_gap_lower":decision(data,alpha=.025)["gap_lower_unnormalized"]},
            "original_column_split_sensitivity":[decision({k:x[i] for k,x in parts.items()})
                                                    for i in range(2)]}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),10) or 0.
    return x


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-zip",type=Path)
    args=ap.parse_args()
    if args.source_zip:
        assert hashlib.sha256(args.source_zip.read_bytes()).hexdigest()==D["zip_sha256"]
        assert source(args.source_zip)==D["data_by_prep"]
    out=(json.dumps(rounded(calculate()),ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        assert target.read_bytes()==out, "stored results differ"
    else:
        target.write_bytes(out)
    print("2487 "+hashlib.sha256(out).hexdigest()[:12])

