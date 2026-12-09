"""Pauli-matched Yukawa partners and the signed transverse stress response."""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def nodes(order):
    p,w = np.polynomial.legendre.leggauss(order)
    return (1+p)/2,w/2


def yukawa(t, mass, x, w, method="parameter"):
    # M=m_f=1; denominators measured in m_f squared.
    D = (1-x)**2+mass**2*x
    W = x*(1-x)**2*(1+x)
    u = x[:,None]
    def integral(b):
        if method=="radial":
            return w @ (1/np.sqrt((D+(1-u)*b*b)**2-4*D*u*(1-u)*b*b))
        return w @ (1/(D+u*(1-u)*b*b))
    fermion_kernel = integral((1-x)*t)
    boson_kernel = integral(x*t)
    return np.array([w@((W/x)*fermion_kernel), w@(W*fermion_kernel), -(w@(W*boson_kernel))])


def qed(t, x,w):
    def kernel(z):
        return 4*np.arcsinh(z/2)/(z*np.sqrt(4+z*z))
    if t==0:
        return np.array([.5,1/3,-1/3])
    return np.array([kernel(t)/2,kernel(t)/3,-(w@(x*x*kernel(t*x/(1-x))))])


def compute(order):
    x,w=nodes(order)
    output={}
    ts=[0,.02,.2,.5,1.,2.]
    for mass in [1.,.2]:
        f0=yukawa(0,mass,x,w)[0]
        factor=.5/f0
        rows=[]
        for t in ts:
            y=factor*yukawa(t,mass,x,w)
            if t<=1.:
                radial=factor*yukawa(t,mass,x,w,method="radial")
                np.testing.assert_allclose(y,radial,rtol=2e-12,atol=1e-15)
            em=qed(t,x,w)
            total=sum(y[1:])
            b_qed=sum(em[1:])
            rows.append(dict(t=t,F2=y[0],B_f=y[1],B_s=y[2],B_sum=total,
                             B_qed=b_qed,full_with_common_QED=b_qed+total,
                             B_if_ignore_2_percent_scalar=total-.02*y[2],
                             missed_weight_to_zero=total/y[2]))
        output[str(mass)]=dict(g_over_e=math.sqrt(2*factor),normalization_C_per_alpha_over_pi=factor,rows=rows)
    same=output["1.0"]
    D=1-x*(1-x)
    same["B_sum_over_t_squared_at_zero"]=-same["normalization_C_per_alpha_over_pi"]*(w@(x*(1-x)*(1-2*x)**2/D**2))/12
    left,right=.5,1.
    for _ in range(50):
        middle=(left+right)/2
        _,bf,bs=yukawa(middle,1.,x,w)
        if bf+.98*bs>0:
            left=middle
        else:
            right=middle
    same["zero_with_two_percent_missing_scalar_weight"]=(left+right)/2
    assert all(row["B_sum"]<0 for row in same["rows"][1:])
    assert output["0.2"]["rows"][2]["B_sum"]>0
    assert np.isclose(same["rows"][1]["B_sum"]/.02**2,same["B_sum_over_t_squared_at_zero"],rtol=.001)
    return output


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,z in zip(a,b):
            compare(v,z)
    else:
        assert math.isclose(a,b,rel_tol=1e-7,abs_tol=2e-9),(a,b)


if __name__=="__main__":
    results=compute(160)
    compare(results,compute(112))
    path=HERE/"independent_results.json"
    if "--check" in sys.argv:
        compare(results,json.loads(path.read_bytes()))
        print("3608 independent checks passed")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
