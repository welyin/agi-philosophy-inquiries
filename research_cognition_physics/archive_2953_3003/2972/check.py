"""Same two latent source records propagated to rotated ports, force correlations and blocks."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def h_binary(p):
    s=np.clip(p,1e-300,1)
    t=np.clip(1-p,1e-300,1)
    return -p*np.log(s)-(1-p)*np.log(t)


def corr(co,sites):
    index=np.asarray(sites)
    dist=index[None,:]-index[:,None]
    values=co[abs(dist)]
    return np.where(dist>=0,values,values.conj())


def density(mat):
    # In the site occupation basis, diagonal blocks of fixed number are
    # det(I-C) times exterior powers of C^T (I-C^T)^(-1).
    n=len(mat); v=mat.T
    base=np.eye(n)-v
    odds=np.linalg.solve(base,v)
    norm=np.linalg.det(base).real
    result=np.zeros((2**n,2**n),complex)
    result[0,0]=norm
    for k in range(1,n+1):
        subs=np.array(list(itertools.combinations(range(n),k)))
        ix=np.sum(2**subs,axis=1)
        minors=odds[subs[:,None,:,None],subs[None,:,None,:]]
        result[np.ix_(ix,ix)]=norm*np.linalg.det(minors)
    assert np.max(abs(result-result.conj().T))<1e-12 and abs(result.trace()-1)<1e-12
    return result


def entropy(rho):
    vals=np.linalg.eigvalsh(rho)
    assert min(vals)>-1e-12
    return -float(np.sum(vals*np.log(np.maximum(vals,1e-300))))


def state(n,tl,tr,j,ls,rs):
    k=(np.arange(n)+.5)*2*math.pi/n
    pos=(k<math.pi)
    f=1/(1+np.exp(-2*j*np.cos(k)/np.where(pos,tl,tr)))
    occ=f+np.where(pos,ls,rs)*(f*(1-f)*np.cos(k))
    assert occ.min()>=0 and occ.max()<=1
    return (np.fft.ifft(occ)[:64]*np.exp(1j*math.pi*np.arange(64)/n),float(h_binary(occ).mean()))


def parity(co,sites):
    c=corr(co,sites)
    return float(np.linalg.det(2*c-np.eye(len(c))).real)


def calculate(cfg):
    ref=read(cfg["source_reference"])[cfg["source_case"]]
    old=read(cfg["force_reference"]); setup=read(cfg["force_setup"])
    wx=old["slope_at_zero"];x=old["zero_spacing"]
    charge=setup["coulomb_energy_length_C"];z=setup["longitudinal_center_offset_z"]
    d=setup["dipole_endpoint_separation_d"]
    wz=charge*sum(-s*b/math.hypot(x,b)**3 for s,b in [(2,z),(-1,z+d),(-1,z-d)])
    tl,tr=ref["temperatures"];n=cfg["number_of_AP_modes"];j=cfg["beam_splitter_bond_J"]
    out={}
    for label,signs in [("gaussian",[(0,0)]),("record_mixture",list(itertools.product([-1,1],repeat=2)))]:
        branches=[state(n,tl,tr,j,l,r) for l,r in signs]
        cov=[entry[0] for entry in branches]
        pmean=float(np.mean([parity(c,[0,1]) for c in cov]))
        assert abs(pmean/4+.25-ref["Gaussian_two_site_double_probability" if label=="gaussian" else
                                   "non_Gaussian_same_cov_double_probability"])<3e-12
        settings=[]
        for fraction in cfg["positive_and_negative_gate_angles_over_pi"]:
            a=math.pi*fraction
            # Rotation on physical rows 1,2. The (0,b) covariance in each branch.
            cross=[math.cos(a)*c[1]+1j*math.sin(a)*c[2] for c in cov]
            settings.append(float(4*wx*np.mean(abs(np.array(cross))**2)))
        bare3=float(np.mean([parity(c,[0,1,2]) for c in cov]))
        assert abs(bare3)<1e-13
        plateau=float(np.var([parity(c,[0,1]) for c in cov]))
        pair_rows={}
        for D in cfg["pair_distances"]:
            joined=np.mean([parity(c,[0,1,D,D+1]) for c in cov])-pmean**2
            pair_rows[str(D)]=dict(parity_covariance=float(joined),force_xx=float(wx**2*joined),
                                   force_xz=float(wx*wz*joined))
        ent={}
        for m in cfg["block_sizes"]:
            matrices=[density(corr(c,range(m))) for c in cov]
            avg=sum(matrices)/len(matrices)
            smix=entropy(avg); cond=float(np.mean([entropy(v) for v in matrices]))
            assert -.00000001<=smix-cond<=math.log(len(cov))+1e-9
            ent[str(m)]=dict(true_entropy=smix, mean_conditional=cond,information_about_source=smix-cond)
        out[label]=dict(force_after_rotation=settings,positive_minus_negative=settings[0]-settings[1],
                        bare_three_site_parity=bare3, connected_by_distance=pair_rows,
                        connected_limit_xx=wx**2*plateau,connected_limit_xz=wx*wz*plateau,
                        entropy_rate=float(np.mean([v for _,v in branches])),block_entropies=ent)
    # The finite sensor has two possible conditional force means = offset + gain * parity.
    # For two independent pairs use (X-X')(Y-Y')/2, including unknown offsets.
    sig=cfg["balanced_source_symbol_sup_error_per_sign"];prior=cfg["common_sign_prior_total_variation"]
    pd=16*sig+6*prior
    gx=cfg["max_readout_range_gain_error_first"];gz=cfg["second_meter_absolute_gain_error"]
    b=cfg["covariance_pairs_each_source"]*cfg["covariance_test_failure_each"]
    def bound(w1,w2,e1,e2,rx,ry):
        return ((abs(w1)+e1)*(abs(w2)+e2)*pd +
                abs(w1)*e2+abs(w2)*e1+e1*e2+2*rx*ry/math.sqrt(b)+cfg["residual_conditional_instrument_covariance"])
    # Use the independently predicted parity covariance magnitude for a tighter gain bound.
    # The following wider boxes are retained so the comparison needs no assumed central value.
    sx=cfg["isolated_rms_per_x_meter"]; sz=cfg["isolated_rms_per_z_meter"]
    box_xx=bound(wx,wx,gx,gx,sx,sx);box_xz=bound(wx,wz,gx,gz,sx,sz)
    one=old["total_halfwidth_each"]+wx*(4*sig+2*prior+2*cfg["beam_angle_error"])+cfg["extra_two_site_gate_and_storage_force_bias"]
    g=out["gaussian"];m=out["record_mixture"]
    assert abs(g["positive_minus_negative"]-m["positive_minus_negative"])>4*one
    for key,delta in [("force_xx",box_xx),("force_xz",box_xz)]:
        assert abs(m["connected_by_distance"]["32"][key]-g["connected_by_distance"]["32"][key])>2*delta
    return dict(gradient_x=wx,gradient_z=wz,ordinary_gate_duration=math.pi/(4*j),
                reversed_gate_duration=3*math.pi/(4*j),cases=out,scalar_force_halfwidth=one,
                covariance_halfwidth_xx=box_xx,covariance_halfwidth_xz=box_xz,
                asymptotic_entropy_deficit_per_site=g["entropy_rate"]-m["entropy_rate"])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    else: np.testing.assert_allclose(a,b,rtol=2e-10,atol=5e-12)


if __name__=="__main__":
    ap=argparse.ArgumentParser();p=ap.add_mutually_exclusive_group(required=True)
    p.add_argument("--write",action="store_true");p.add_argument("--check",action="store_true")
    args=ap.parse_args(); data=calculate(read("inputs.json"));target=HERE/"results.json"
    if args.write: target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    else:
        compare(data,read("results.json"))
        print("2972 shared source signs, three-site mixer, remote forces and true block entropies verified")
