"""Two helicities in measured K-muon strips. Minimize over arbitrary x-dependent form factors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rounded(value):
    return round(float(value), 7) or 0.


def rows(cfg, cut, segments):
    xa, xb, yl, yu, angular_cut = cut[:5]
    m, f = cfg["mass_K_MeV"], cfg["f_K_MeV"]
    r = (cfg["mass_mu_MeV"]/m)**2
    assert xb < 1-np.sqrt(r)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    dx = (xb-xa)/segments
    x = (xa + dx*(np.arange(segments)[:,None] + (nodes+1)/2)).ravel()[:,None]
    wx = np.tile(dx*weights/2, segments)
    physical_low = 1-x+x*r/(1-x)
    # In this photon interval cos(theta) decreases with the shifted muon variable.
    low_limit = physical_low.copy()
    high_limit = np.ones_like(x)
    if angular_cut > -1:
        for _ in range(54):
            y = (low_limit+high_limit)/2
            cos_theta = (y+r-2-2*(y-1)/x)/np.sqrt((y+r)**2-4*r)
            allowed = cos_theta > angular_cut
            low_limit = np.where(allowed, y, low_limit)
            high_limit = np.where(allowed, high_limit, y)
    lower = np.maximum(physical_low,yl)
    upper = np.maximum(lower,np.minimum(high_limit,yu))
    y = lower+(upper-lower)*(1+nodes)/2
    wy = (upper-lower)*weights/2
    z = x+y-1
    base = (z+r)*(1-x)-r
    ib = (1-y)/(x*x*z)*(x*x+2*(1-x)*(1-r)-2*x*r*(1-r)/z)
    sd_plus = z*base
    sd_minus = -(1-y)*((y-1+r)*(1-x)-r)
    int_plus = -(1-y)*base/(x*z)
    int_minus = (1-y)*(x*x+base)/(x*z)
    def integrate(kernel):
        return (kernel*wy).sum(axis=1)
    point = integrate(ib)
    scale = m/f
    quadratic = scale**2/(4*r)*np.array([integrate(sd_plus),integrate(sd_minus)])
    linear = -scale*np.array([integrate(int_plus),integrate(int_minus)])
    norm = wx@point
    assert np.all(quadratic > 0) and norm > 0
    return x.ravel(), wx, point/norm, linear/norm, quadratic/norm


def helicities(x, pars):
    a, b, v, w = pars
    return np.array([v+w*x+a+b*x,v+w*x-a-b*x])


def rate(row, pars):
    x, wx, point, lin, quad = row
    form = helicities(x,pars)
    return wx@(point+(lin*form+quad*form**2).sum(axis=0))


def floor(row):
    _, wx, point, lin, quad = row
    return wx@(point-(lin**2/(4*quad)).sum(axis=0))


def joint_floor(ra, rb, multiplier):
    x, wx, p, l, q = ra
    y, wy, v, m, n = rb
    np.testing.assert_allclose(x,y)
    np.testing.assert_allclose(wx,wy)
    a = q+multiplier*n
    assert np.all(a>0)
    return wx@(p+multiplier*v-((l+multiplier*m)**2/(4*a)).sum(axis=0))


def shared_shape(ra, rb, pars):
    """Signed pair of strip integrals. The positive F- curvature is proved in the note."""
    x, wx, p, lin, quad = ra
    _, _, other_p, other_lin, other_quad = rb
    l = lin-0.5*other_lin
    q = quad-0.5*other_quad
    assert np.all(q[1]>0)
    plus = helicities(x,pars)[0]
    minimizer = -l[1]/(2*q[1])
    envelope = p-.5*other_p + l[0]*plus + q[0]*plus**2 - l[1]**2/(4*q[1])
    floor_fixed = wx@envelope
    widths = [0.,.03,.10]
    robust = {}
    for width in widths:
        worst_loss = wx@(np.abs(l[0]+2*q[0]*plus)*width+np.abs(q[0])*width**2)
        robust[str(width)] = rounded(floor_fixed-worst_loss)
    return {"signed_R_I_minus_half_R_O_sharp_at_lattice_Fplus":rounded(floor_fixed),
            "any_complex_Fminus_minimizer_minmax":list(map(rounded,(min(minimizer),max(minimizer)))),
            "certified_lower_estimates_by_Fplus_disk_radius":robust}


def get(cfg, segments):
    pars = np.array(cfg["lattice_AV_slopes"])
    sigma = np.array(cfg["lattice_sigma"])
    cov_blocks = [np.array([[1,r],[r,1]])*np.outer(s,s)
                  for r,s in zip((cfg["A0_A1_corr"],cfg["V0_V1_corr"]),sigma.reshape(2,2))]
    matrix, strips = {}, {}
    for name,cut in cfg["cuts"].items():
        row = rows(cfg,cut,segments)
        matrix[name] = row
        pred = rate(row,pars)
        grad = np.array([(rate(row,pars+e)-rate(row,pars-e))/2 for e in np.eye(4)])
        block_se = [np.sqrt(g@cov@g) for cov,g in zip(cov_blocks,grad.reshape(2,2))]
        x, wx, _, linear, quadratic = row
        form = helicities(x,pars)
        cross = [wx@(a*b) for a,b in zip(linear,form)]
        square = [wx@(a*b*b) for a,b in zip(quadratic,form)]
        assert abs(1+sum(cross)+sum(square)-pred)<1e-12
        strips[name] = {"QCD_linear_fit":rounded(pred),
                        "integ_minus_printed":rounded(pred-cut[7]),
                        "linearized_FF_sigma_outer":list(map(rounded,
                           (abs(block_se[0]-block_se[1]),sum(block_se)))),
                        "interference_plus_minus":list(map(rounded,cross)),
                        "square_plus_minus":list(map(rounded,square)),
                        "sharp_any_complex_F_floor":rounded(floor(row)),
                        "fixed_Fplus_any_complex_Fminus_floor":rounded(wx@(
                            row[2]+linear[0]*form[0]+quadratic[0]*form[0]**2
                            -linear[1]**2/(4*quadratic[1]))),
                        "measured":cut[5],"measured_error":cut[6]}
    contrasts = {}
    for expt in ("ISTRA","OKA"):
        lo,hi=[k for k in matrix if k.startswith(expt)]
        obs=[cfg["cuts"][k][5:7] for k in (lo,hi)]
        theory_ratio=rate(matrix[hi],pars)/rate(matrix[lo],pars)
        # Cross-multiplied residual has exactly zero expectation for an arbitrary common normalization.
        residual=theory_ratio*obs[0][0]-obs[1][0]
        worst=abs(theory_ratio)*obs[0][1]+obs[1][1]
        contrasts[expt]={"high_over_low_QCD":rounded(theory_ratio),
                         "high_over_low_data":rounded(obs[1][0]/obs[0][0]),
                         "residual_high_low":rounded(residual),
                         "max_linear_sd_unknown_exp_covariance":rounded(worst)}
    higha,highb = (matrix[n] for n in ("ISTRA_high_11","OKA_high_10"))
    mixed=joint_floor(higha,highb,1)
    witness = shared_shape(higha,highb,pars)
    obs_a,err_a=cfg["cuts"]["ISTRA_high_11"][5:7]
    obs_b,err_b=cfg["cuts"]["OKA_high_10"][5:7]
    obs_contrast=obs_a-obs_b/2
    witness["data_central_and_one_reported_width_box_upper"]=[
        rounded(obs_contrast),rounded(obs_contrast+err_a+err_b/2)]
    return {"strips":strips,"normalization_free_contrasts":contrasts,
            "shared_high_strip_witness":witness,
            "high_equal_weight_sum":{"any_common_F_sharp_floor":rounded(mixed),
                          "independently_minimized_sum":rounded(floor(higha)+floor(highb)),
                          "data":rounded(cfg["cuts"]["ISTRA_high_11"][5]+cfg["cuts"]["OKA_high_10"][5])}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    opt=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    answer=get(cfg,96)
    test=get(cfg,48)
    for name,strip in answer["strips"].items():
        for k in ("QCD_linear_fit","sharp_any_complex_F_floor"):
            assert abs(strip[k]-test["strips"][name][k])<1e-5
    assert abs(answer["shared_high_strip_witness"]["signed_R_I_minus_half_R_O_sharp_at_lattice_Fplus"]
               -test["shared_high_strip_witness"]["signed_R_I_minus_half_R_O_sharp_at_lattice_Fplus"])<1e-5
    answer["integration_doubling_abs_tolerance"]=1e-5
    body=json.dumps(answer,sort_keys=True,indent=2)+"\n"
    target=HERE/"results.json"
    if opt.check:
        assert json.loads(target.read_bytes())==answer
    else:
        target.write_text(body,encoding="utf-8")
    print("1979",hashlib.sha256(body.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
