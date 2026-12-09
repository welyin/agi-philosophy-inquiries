"""Reanalyse published measured columns of Veillon et al., Fig. 2a,d."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = "Zenodo V2/Plotted data/Figure2 - S(Ib) and F(eVskT)/"
FILES = ["Figure2d_F(eVskT)_1s3.dat", "Figure2a_S(Ib)_1s3.dat",
         "Figure2ainset_tau(V)_1s3.dat"]
E_CHARGE = 1.602176634e-19
KB = 1.380649e-23


def read_source(path):
    digests = {}
    tables = []
    with ZipFile(path) as archive:
        for filename in FILES:
            raw = archive.read(BASE+filename)
            digests[filename] = hashlib.sha256(raw).hexdigest()
            tables.append([line.split() for line in raw.decode().splitlines()[1:] if line.strip()])
    rows = []
    assert len(set(map(len, tables))) == 1
    for fano, noise, gates in zip(*tables):
        if float(fano[0]) != 0:
            rows.append([float(fano[0]), float(fano[1]), float(noise[0]),
                         float(noise[1]), float(gates[0]), float(gates[1])])
    return {"sha256_members": digests, "rows": rows}


def imag_digamma(z):
    # Psi(z)=Psi(z+12)-sum_{j=0}^{11}1/(z+j); Bernoulli expansion in the right half-plane.
    w = z + 12
    inv = 1 / w
    u = inv**2
    tail = np.log(w) - inv/2 - u*(1/12-u*(1/120-u*(1/252-u*(1/240-u/132))))
    for j in range(12):
        tail -= 1 / (z + j)
    return tail.imag


def fano(x, q, delta):
    return (2*q/np.pi)*imag_digamma(2*delta + 1j*q*x/(2*np.pi))


def rms(y):
    return float(np.sqrt(np.mean(y*y)))


def search(x, y, weights, fixed=None):
    def loss(pair):
        q, delta = pair
        if not (.12 <= q <= .8 and .04 <= delta <= .8):
            return np.inf
        return rms(weights*(fano(x,q,delta)-y))
    delta_coarse = [fixed] if fixed is not None else np.linspace(.04,.8,20)
    best = min(product(np.linspace(.12,.8,18),delta_coarse),key=loss)
    for scale in range(1,14):
        step=.04*2**-scale
        dx=[0] if fixed is not None else [-2,-1,0,1,2]
        best=min([(best[0]+i*step,best[1]+j*step) for i,j in product([-2,-1,0,1,2],dx)],key=loss)
    return tuple(float(n) for n in best)


def estimate(rows):
    arr=np.array(rows)
    signed_x,signed_f,ib,noise,voltage,tau=arr.T
    x,y=np.abs(signed_x),np.sign(signed_x)*signed_f
    low=x<=.25*max(x)
    high=x>=.65*max(x)
    middle=~(low | high)
    train=~middle
    groups={"low":low,"high":high,"unfitted_middle":middle}
    estimates={}
    for label,weights in [("equal_F",np.ones_like(x)),("equal_noise",np.abs(ib)/max(abs(ib)))]:
        for model,fixed in [("free",None),("electron_shape",.5)]:
            q,de=search(x[train],y[train],weights[train],fixed)
            predicted=fano(x,q,de)
            diff=predicted-y
            item={"q_over_e":q,"delta":de,"rmse_F":{k:rms(diff[m]) for k,m in groups.items()},
                  "rmse_noise_e_31_A2_per_Hz":{k:rms((2*E_CHARGE*np.abs(ib)*diff)[m])/1e-31 for k,m in groups.items()},
                  "holdout_F_by_polarity":{str(s):rms(diff[middle & (np.sign(signed_x)==s)]) for s in [-1,1]}}
            estimates[label+"_"+model]=item
    q,delta=[estimates["equal_F_free"][k] for k in ["q_over_e","delta"]]
    def sensitivity(mask):
        der=np.column_stack([(fano(x[mask],q*np.exp(.0001),delta)-fano(x[mask],q*np.exp(-.0001),delta))/.0002,
                            (fano(x[mask],q,delta*np.exp(.0001))-fano(x[mask],q,delta*np.exp(-.0001)))/.0002])
        sv=np.linalg.svd(der,compute_uv=False)
        return {"log_parameters_singular_values":sv.tolist(),"condition_number":float(sv[0]/sv[1])}
    # Sign-correct back-calculation confirms the same physical zero-bias subtraction/charge units.
    from_noise=noise/(2*E_CHARGE*ib)
    cross=np.max(abs(from_noise-signed_f))
    # Independent of q, T and the digamma fit: monotone F implies mean(mid)<=mean(high).
    bump=float(np.mean(y[middle])-np.mean(y[high]))
    sigma_f=1e-31/(2*E_CHARGE*np.abs(ib))
    box_width=float(np.mean(sigma_f[middle])+np.mean(sigma_f[high]))
    ordering={"mean_mid_minus_high":bump,"minimum_maximum_absolute_F_residual":max(0.,bump/2),
              "excess_noise_one_SE_box_width_in_F":box_width,
              "minimum_ordering_gap_in_that_box":bump-box_width,
              "by_polarity":{str(s):float(np.mean(y[middle & (np.sign(signed_x)==s)])-
                        np.mean(y[high & (np.sign(signed_x)==s)])) for s in [-1,1]}}
    check_grid=np.linspace(.1,80,100)
    u=check_grid/3
    np.testing.assert_allclose(fano(check_grid,1/3,.5),(1/3)*(1/np.tanh(u/2)-2/u),atol=2e-12)
    return {"bands":{k:{"rows":int(np.sum(m)),"x_range":[float(min(x[m])),float(max(x[m]))],
                         "folded_mean_F":float(y[m].mean())} for k,m in groups.items()},
            "fit":estimates,"monotonic_shape_test":ordering,
            "sensitivity":{k:sensitivity(m) for k,m in {**groups,"full_training":train}.items()},
            "extreme_bias_folded_F_mean":float(np.mean(y[x==max(x)])),
            "same_exposure_noise_to_F_max_diff":float(cross),
            "inferred_plotted_temperature_mK":float(np.median(E_CHARGE*voltage/(signed_x*KB))*1000),
            "tau_dc_range_nonzero":[float(min(tau)),float(max(tau))]}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): verify(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-8)


if __name__=="__main__":
    pa=argparse.ArgumentParser()
    pa.add_argument("--source-zip",type=Path,help="optional author data archive V2")
    pa.add_argument("--check",action="store_true")
    args=pa.parse_args()
    d=json.loads((HERE/"experiment_inputs.json").read_text(encoding="utf8"))
    if args.source_zip:
        src=read_source(args.source_zip)
        assert src==d["measured"]
    results=estimate(d["measured"]["rows"])
    path=HERE/"experiment_results.json"
    if args.check:
        verify(results,json.loads(path.read_text(encoding="utf8")))
        print("3782 experimental same-contact Fano holdout verified.")
    else:
        path.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
