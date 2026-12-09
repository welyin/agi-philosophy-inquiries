"""Forward color residues from matrices; spin-two finite difference in the decuplet."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def invariant_color(n):
    basis=[]
    for i in range(n):
        for j in range(i+1,n):
            a=np.zeros((n,n),complex)
            b=np.zeros_like(a)
            a[i,j]=a[j,i]=0.5
            b[i,j],b[j,i]=-0.5j,0.5j
            basis.extend([a,b])
    for r in range(1,n):
        basis.append(np.diag([1]*r+[-r]+[0]*(n-r-1))/math.sqrt(2*r*(r+1)))
    adj=[]
    for t in basis:
        adj.append(np.array([[2*np.trace(u@(t@v-v@t)) for v in basis] for u in basis]))
    dot=2*sum(np.kron(t,t) for t in adj)
    np.testing.assert_allclose(dot,dot.conj().T)
    eigen=np.linalg.eigvalsh(dot)
    labels=np.rint(eigen).astype(int)
    np.testing.assert_allclose(eigen,labels,atol=1e-10)
    return np.unique(labels,return_counts=True)


def run(c):
    experiment=json.loads((HERE/c["prior"]).read_bytes())
    alpha=4/experiment["slope_pole_in_mass_squared"]
    mass=abs(experiment["kk_number"])/experiment["spectator_circle_radius"]
    p0=experiment["cm_momentum"]
    x=alpha*p0**2
    rows={}
    amplitudes={}
    for n in (2,3):
        channel,mults=invariant_color(n)
        amps=x*(x-channel)
        rates=amps**2
        probabilities=mults*rates/sum(mults*rates)
        amplitudes[n]=dict(zip(map(int,channel),amps))
        rows[str(n)]=[{"twice_color_eigenvalue":int(v),"multiplicity":int(d),
                       "normalized_signed_residue":round(float(s),10),
                       "unpolarized_outgoing_probability":round(float(p),10)}
                      for v,d,s,p in zip(channel,mults,amps,probabilities)]
    np.testing.assert_array_equal(list(amplitudes[3]),[-6,-3,0,2])
    ratio=abs(amplitudes[2][-4]/amplitudes[2][-2])
    fitted_x=(4-2*ratio)/(ratio-1)
    np.testing.assert_allclose(fitted_x,x)
    color_ratio=(1+6/fitted_x)**2
    soft_ratio=2*fitted_x*math.cos(math.radians(c["soft_holdout_angle_degrees"]))**2/3
    np.testing.assert_allclose(color_ratio,(amplitudes[3][-6]/amplitudes[3][0])**2)
    psq=np.array(c["forward_momentum_squared"])
    y=mass**2+2*psq
    step=y[1]-y[0]
    np.testing.assert_allclose(np.diff(y),step)
    a2=alpha/2
    curvature=[]
    for kk in (1,-1):
        values=(a2*(y-kk*mass**2))**2
        diff=values[2]-2*values[1]+values[0]
        # Trace subtraction in four dimensions leaves at most a linear term in y.
        tensor=a2*a2*(y**2-mass**4/2)
        np.testing.assert_allclose(np.diff(values-tensor,n=2),0.,atol=1e-12)
        np.testing.assert_allclose(diff,2*a2*a2*step**2)
        curvature.append({"kk_relative_sign":kk,"residues":np.round(values,10).tolist(),
                          "second_difference":round(float(diff),10)})
    return {"fusion_channels":rows,"weak_two_channel_modulus_ratio":round(float(ratio),10),
            "x_inferred_without_heavy_pole":round(float(fitted_x),10),
            "color_singlet_over_decuplet_per_input_pole_rate":round(float(color_ratio),10),
            "color_soft_tensor_over_vector_30deg":round(float(soft_ratio),10),
            "boost_invariants":np.round(y,10).tolist(),"curvature":curvature}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert result==json.loads((HERE/"results.json").read_bytes())
        print("3158 adjoint products, conditional spectrum and boost differences OK")
    else:
        print(json.dumps(result,indent=2))
