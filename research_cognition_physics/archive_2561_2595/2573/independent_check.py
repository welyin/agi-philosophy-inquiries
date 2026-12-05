"""Energy-pair thinning versus raw registered heat. All tabulated values are model designs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

H = .02
T = .4
M_BITS = 12
CELLS = 128


def quadrature(lo,hi,order):
    x,w=np.polynomial.legendre.leggauss(order)
    return (hi+lo+(hi-lo)*x)/2, (hi-lo)*w/2


def gamma_pair(z):
    return z/np.sinh(z)


def kernel(y,z,delta):
    x,v=np.sqrt(y),np.sqrt(z)
    t=T*(z-y-delta)/2
    sinc=lambda a: np.sinc(a/np.pi)
    hann=sinc(t)+(sinc(t+np.pi)+sinc(t-np.pi))/2
    return gamma_pair((x+v)/2)*gamma_pair((v-x)/2)*hann**2


def disk_volume(center):
    def primitive(y):
        x=math.sqrt(y)
        return 2*(x*math.cosh(x)-math.sinh(x))
    return primitive(center+H)-primitive(center-H)


def lower_and_upper(a,b):
    x0,x1,z0,z1=map(math.sqrt,(a-H,a+H,b-H,b+H))
    g=lambda w:w/math.sinh(w)
    return (g((x1+z1)/2)*g((z1-x0)/2)*math.cos(T*H)**2,
            g((x0+z0)/2)*g((z0-x1)/2))


def rounded_energy(v,center):
    idx=np.minimum(CELLS-1,np.maximum(0,np.floor((v-(center-H))*CELLS/(2*H))))
    return center-H+(idx+.5)*(2*H/CELLS)


def directional(a,b,edge,c,order):
    # Source occupies a narrow 1/20 share at a specified edge; normalized as a classical input.
    lo,hi=(a-H,a-H+2*H/20) if edge=="low" else (a+H-2*H/20,a+H)
    y,w=quadrature(lo,hi,order)
    z,t=quadrature(b-H,b+H,order)
    measure=(w/(hi-lo))[:,None]*(t*np.sinh(np.sqrt(z)))[None,:]
    original=kernel(y[:,None],z[None,:],b-a)
    accept=c/original
    assert 0<accept.min()<=accept.max()<=1
    filtered=kernel(rounded_energy(y,a)[:,None],rounded_energy(z,b)[None,:],b-a)
    integer_probability=np.floor(2**M_BITS*c/filtered)/2**M_BITS
    assert integer_probability.min()>=0 and integer_probability.max()<=1
    raw=float(np.sum(measure*original))
    thin=float(np.sum(measure*original*accept))
    quant=float(np.sum(measure*original*integer_probability))
    var_extra=float(np.sum(measure*original*accept*(1-accept)))
    assert abs(thin/(c*disk_volume(b))-1)<3e-12
    return raw,thin,quant,var_extra


def exponential_volume(center,alpha):
    y,w=quadrature(center-H,center+H,32)
    return float(w@np.exp(alpha*np.sqrt(y)))


def calibrated_exponent(target):
    lo,hi=0.,2.
    for _ in range(50):
        mid=(lo+hi)/2
        if exponential_volume(4,mid)/exponential_volume(1,mid)<target:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def run():
    rows=[]
    for a,b,ea,eb in ((1,4,"high","low"),(4,9,"low","high"),(1,9,"high","high")):
        c,upper=lower_and_upper(a,b)
        pay=[]
        for i,j,edge in ((a,b,ea),(b,a,eb)):
            raw,accepted,quant,extra=directional(i,j,edge,c,64)
            cross=directional(i,j,edge,c,32)
            assert abs(raw-cross[0])<1e-11
            assert abs(accepted-cross[1])<1e-11
            pay.append((raw,accepted,quant,extra))
        log_error=(H/CELLS)*(.5/math.sqrt(a-H)+.5/math.sqrt(b-H)+2*T/math.cos(T*H))
        up,down=pay
        ratio=disk_volume(b)/disk_volume(a)
        measured=up[2]/down[2]/ratio
        robust=math.exp(log_error)/(math.exp(-log_error)-upper/(c*(2**M_BITS)))
        assert 1/robust<=measured<=robust
        y=np.array([a-H,a+H])[:,None]
        z=np.array([b-H,b+H])[None,:]
        corners=kernel(y,z,b-a)
        separability=float(corners[0,0]*corners[1,1]/(corners[0,1]*corners[1,0]))
        assert abs(separability-1)>1e-8
        rows.append({"centers":[a,b],"source_edges":[ea,eb],
                     "c_from_kernel_only":round(c,10),"target_ratio":round(ratio,9),
                     "raw_ratio_arbitrary_sources":round(up[0]/down[0],9),
                     "physical_signature_ratio":round(up[1]/down[1],9),
                     "signature_fractions_of_raw_JT_probe_hits":[round(a[1]/a[0],8) for a in pay],
                     "extra_Bernoulli_variance_per_common_weak_gain":[round(a[3],10) for a in pay],
                     "digital_ratio_relative_to_target_64_point_example":round(measured,9),
                     "digital_ratio_worst_factor":round(robust,9),
                     "kernel_four_corner_product_cross_ratio":round(separability,10)})
    alpha=calibrated_exponent(rows[0]["target_ratio"])
    pred=exponential_volume(9,alpha)/exponential_volume(4,alpha)
    return {"round":2573,"E_over_unit_halfwidth":H,"T_times_unit":T,
            "energy_cells":CELLS,"fair_source_bits":M_BITS,"three_pairs":rows,
            "geometric_exponent_fit_first_pair":round(alpha,9),
            "third_window_predicted_adjacent_ratio":round(pred,9),
            "third_window_disk_ratio":rows[1]["target_ratio"],
            "relative_third_window_difference":round(rows[1]["target_ratio"]/pred-1,9)}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    dest=Path(__file__).with_name("independent_results.json")
    if ap.parse_args().check:
        if raw!=dest.read_bytes():
            raise SystemExit("independent results differ")
    else:
        dest.write_bytes(raw)
    print("2573 independent",hashlib.sha256(raw).hexdigest()[:12])
