"""Four-dimensional Einstein-frame mass derivatives and charges for six-torus KK probes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
D=6


def basis():
    result=[]
    for k in range(1,D):
        diag=np.zeros(D)
        diag[:k]=1
        diag[k]=-k
        result.append(np.diag(diag/math.sqrt(k*(k+1))))
    for a in range(D):
        for b in range(a):
            s=np.zeros((D,D))
            s[a,b]=s[b,a]=1/math.sqrt(2)
            result.append(s)
    arr=np.array(result)
    assert np.allclose(np.einsum("aij,bij->ab",arr,arr),np.eye(20))
    return arr


def logmass(n,breathing,s):
    val,vec=np.linalg.eigh(s)
    mixture=(vec.T@n)**2
    return -4*breathing+.5*math.log(mixture@np.exp(-2*val))


def gradient(n,tensors,h):
    zero=np.zeros((D,D))
    volume=(logmass(n,h/np.sqrt(24),zero)-logmass(n,-h/np.sqrt(24),zero))/(2*h)
    shapes=np.array([(logmass(n,0,h*s)-logmass(n,0,-h*s))/(2*h) for s in tensors])
    return volume,shapes


def directions():
    e1,e2=np.eye(D)[:2]
    return {"parallel":(e1,e1),"opposite":(e1,-e1),"orthogonal":(e1,e2),
            "oblique":(np.array([2.,2.,1.,0,0,0]),np.array([2.,-1.,2.,0,0,0]))}


def compute():
    tensors=basis()
    pairs={}
    for label,(a,b) in directions().items():
        direction=(a@b)/(np.linalg.norm(a)*np.linalg.norm(b))
        av,ash=gradient(a,tensors,1e-5)
        bv,bsh=gradient(b,tensors,1e-5)
        vol=av*bv
        shape=ash@bsh
        vector=-2*direction
        full=.5+vol+shape+vector
        sign_averaged=.5+vol+shape
        assert abs(vol-2/3)<2e-10
        assert abs(shape-(direction**2-1/6))<3e-10
        assert abs(full-(1-direction)**2)<4e-10
        pairs[label]={"cos":direction,"einstein":.5,"volume_from_finite_mass_variation":vol,
            "shape_from_20_independent_mass_variations":shape,"graviphoton":vector,
            "signed_H":full,"independent_sign_average_H":sign_averaged}
    axes=np.eye(D)
    mus={"A":np.array([.75,.25,0,0,0,0]),"B":np.array([.25,.75,0,0,0,0]),
         "uniform":np.ones(D)/6}
    S={label:(axes.T*w)@axes for label,w in mus.items()}
    ensemble={}
    for i in mus:
        for j in mus:
            a,b=mus[i],mus[j]
            total=0.
            for p,x in zip(a,axes):
                for q,y in zip(b,axes):
                    for i1 in [-1,1]:
                        for i2 in [-1,1]:
                            total+=p*q*(1-i1*i2*(x@y))**2/4
            assert math.isclose(total,1+np.trace(S[i]@S[j]),rel_tol=2e-14)
            ensemble[i+j]=total
    contrast=ensemble["AA"]+ensemble["BB"]-2*ensemble["AB"]
    assert math.isclose(contrast,np.sum((S["A"]-S["B"])**2))
    return {"dimension":D,"shape_scalar_count":len(tensors),"mass_derivative_step":1e-5,
        "signed_pairs":pairs,"independently_sampled_neutral_ensembles":ensemble,
        "pure_shape_two_ensemble_contrast":contrast,
        "max_mixed_to_GR_ratio_after_same_ensemble_slow_calibration":.5/ensemble["uniformuniform"],
        "correlated_signs_with_isotropic_marginals":{"always_identical_signed_vector":0,
            "always_opposite_signed_vector":4,"independent_draws":ensemble["uniformuniform"]}}


def close(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in b)
    if isinstance(b,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-8,abs_tol=3e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=compute()
    location=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert close(data,json.loads(location.read_text(encoding="utf-8")))
    else:
        location.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS: six-torus Einstein-frame scalar gradients, signed vector exchanges and shape contrast")
