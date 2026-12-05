"""Compression of the site-swap channel into complete stress and low-mode records."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def wavevectors(count, a):
    return (2*np.sin(np.pi*np.fft.fftfreq(count))/a)**2

def stress(q, x, p, volume):
    # Arrays contain uncentered second moments of centered fields; a real
    # oscillator for each real degree of freedom, using the full Fourier count.
    w2 = 1+q[0]+q[1]+q[2]
    rho = np.sum((p+w2*x)/2)/volume
    common = np.sum((p-w2*x)/2)/volume
    return float(rho), [float(common+np.sum(k*x)/volume) for k in q]

def calculate():
    cfg = read(HERE/"inputs.json")
    geom = read(HERE/cfg["geometry"])
    rect = read(HERE/cfg["shape_data"])["rectangles_in_inverse_higgs_mass"][cfg["box"]]
    bank = read(HERE/cfg["readout"])["initial_bank_per_site_over_m"]
    spacing = geom["initial_spacing_times_mass"]
    n = [round(v/spacing) for v in rect+[geom["normal_length_in_inverse_mass"]]]
    count = math.prod(n)
    volume = count*spacing**3
    q = np.meshgrid(*[wavevectors(i,spacing) for i in n], indexing="ij", sparse=True)
    w = np.sqrt(1+q[0]+q[1]+q[2])
    lo,hi = cfg["high_z_index_interval"]
    high = ((lo<=np.arange(n[2])) & (np.arange(n[2])<=hi))[None,None,:]
    ratio = float(high.mean())
    angle = 2*math.log(2)/cfg["squeeze_r_log_two_over"]
    factor = 1+high*(math.cosh(angle)-1)
    x = factor/(2*w)
    p = factor*w/2
    d = high*math.sinh(angle)/2
    rho, pressures = stress(q,x,p,volume)
    assert np.max(abs(x*p-d**2-0.25)) < 3e-15
    x0,p0,d0 = float(x.mean()),float(p.mean()),float(d.mean())
    assert math.isclose(spacing**3*rho,p0)
    assert math.isclose(spacing**3*(rho-sum(pressures)),x0,rel_tol=1e-11)
    # A distinct stationary number occupation exercises the same trace theorem.
    nspec = (high * (q[0]>1)).astype(float)
    xst, pst = (nspec+0.5)/w, (nspec+0.5)*w
    rst,pst_i = stress(q,xst,pst,volume)
    assert math.isclose(spacing**3*(rst-sum(pst_i)), xst.mean(),rel_tol=1e-11)
    assert math.isclose(spacing**3*rst,pst.mean())
    c = cfg["quadrature_p_weight"]
    intervals = {}
    for name,z in (("positive",1),("negative",-1)):
        vk = x+c*c*p+2*c*z*d
        mean = float(vk.mean())
        # A real circulant covariance and independent fair signs give the
        # exact trace formula for the variance of the random quadratic form.
        mask_var = 2*float(np.var(vk))/count
        base = math.exp(-mean/2)
        intervals[name]=[base-2e-13,base+mask_var/8+2e-13]
    diff = intervals["negative"][0]-intervals["positive"][1]
    upper = intervals["negative"][1]-intervals["positive"][0]
    elementary = (2*c*d0)*math.exp(-(.625+c*c*w.max()*math.cosh(angle)/2+2*c*d.max())/2)
    assert 0 < elementary < diff < upper
    margin = diff/2-cfg["single_shot_expected_score_error"]
    samples = math.ceil(2*math.log(2/cfg["both_hypotheses_failure_cap"])/margin**2)
    pair_read = (p0 + np.mean((1 + q[0]+q[1]+q[2])*(x+x0)/2))/1.0
    # Pair: one symmetric mode unchanged and the dephased relative mode;
    # both onsite P means unchanged.
    assert pair_read < bank
    derivative_gap = 4*float(np.sum(np.broadcast_to((q[2]-q[0])*d,w.shape)))/volume
    return {"sites":n, "high_fraction":ratio, "single_copy_rho":rho, "single_copy_pressures":pressures,
            "onsite_QQ":x0, "onsite_PP":p0, "relative_post_low_QP_abs":d0,
            "source_energy_per_site_two_after":float(pair_read),
            "cosine_mean_intervals":intervals, "cosine_difference_interval":[diff,upper],
            "elementary_difference_lower":float(elementary), "minimum_registered_margin":margin,
            "independent_pairs_each_hypothesis":samples,
            "post_read_derivative_gap_pz_minus_px_per_m5":derivative_gap,
            "Ramsey_added_field_energy_over_m":(1+c*c)/4}

def equal(x,y):
    if isinstance(x,dict): return x.keys()==y.keys() and all(equal(v,y[k]) for k,v in x.items())
    if isinstance(x,list): return len(x)==len(y) and all(equal(i,j) for i,j in zip(x,y))
    return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-13)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    value=calculate()
    f=HERE/"results.json"
    if args.check:
        assert equal(value,read(f))
    else:
        f.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(value["cosine_difference_interval"],value["independent_pairs_each_hypothesis"])
