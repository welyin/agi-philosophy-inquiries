"""Finite cloud, harmonic electric potentials and an independent quadratic Stark readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

RESULT=Path(__file__).with_name("independent_results.json")


def mv(mat, vec):
    return [sum(x*y for x,y in zip(row,vec)) for row in mat]


def point_test():
    E=(.31,-.22,.47)
    H=[(.2,.1,-.12),(.1,.25,.07),(-.12,.07,-.45)]
    q,alpha,m=.09,.7,1.3
    field_strength=.4
    base_frequency, stark=9.3,-.21
    gravity=(.02,-.04,-1.)
    def response(b):
        field=[e+extra for e,extra in zip(E,b)]
        hf=mv(H,field)
        a=[g+(q*e+alpha*h)/m for g,e,h in zip(gravity,field,hf)]
        nu=base_frequency+stark*sum(e*e for e in field)
        return a,nu
    a0,n0=response([0]*3)
    slope=[[0]*3 for _ in range(3)]
    detected=[]
    for j in range(3):
        b=[0]*3
        b[j]=field_strength
        ap,np=response(b)
        am,nm=response([-x for x in b])
        delta2=np+nm-2*n0
        detected.append(field_strength*(np-nm)/(2*delta2))
        for i in range(3):
            slope[i][j]=(ap[i]-am[i])/(2*field_strength)
    estimated_qm=sum(slope[i][i] for i in range(3))/3
    g=[a-b for a,b in zip(a0,mv(slope,detected))]
    assert abs(estimated_qm-q/m)<5e-15
    assert max(abs(a-b) for a,b in zip(g,gravity))<1e-13
    return {"reconstructed_charge_over_mass":round(estimated_qm,9),
            "reconstructed_E":[round(x,9) for x in detected],
            "reconstructed_acceleration":[round(x,9) for x in g]}


def cloud_test():
    e,h,alpha=1.,.6,.2
    for t in (-1.,1.):
        for s in (-1.,1.):
            field=e*(3*s-s**3)/2+t*h*(s*s-1)/2
            gradient=e*(3-3*s*s)/2+t*h*s
            assert (field,gradient)==(s*e,t*s*h)
    for b in ((0.,0.,0.),(.3,-.4,.2),(0.,1.2,0.),(-.6,.12,0.)):
        data=[]
        for t in (-1.,1.):
            g=1.-t*alpha*h*e
            accels=[]; lines=[]
            for s in (-1.,1.):
                e0=s*e
                k=t*s*alpha*h
                accels.append(tuple(round(x,11) for x in (g+k*(e0+b[0]),-k*b[1],0.)))
                lines.append(round((e0+b[0])**2+b[1]**2+b[2]**2,11))
            data.append((sorted(accels),sorted(lines)))
        assert data[0]==data[1]
    qbound=.71e-9*1.602176634e-19
    one_g_field=1.67e-27*9.81/qbound
    return {"indistinguishable_accelerations_before_spatial_pairing":[1-alpha*h*e,1+alpha*h*e],
            "bias_times_gradient_error_each_model":round(alpha*h*e,10),
            "illustrative_stochastic_charge_limit_1sigma_ppb":.71,
            "field_V_per_m_for_one_g_at_limit_and_assumed_mass":round(one_g_field,5),
            "assumed_mass_kg":1.67e-27,
            "field_V_per_m_for_0.13g_at_same_limit":round(.13*one_g_field,5)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps({"dimensionless_single_pixel":point_test(),"two_site_challenge":cloud_test()},
                    indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    if args.check:
        if RESULT.read_text(encoding="utf-8")!=data:
            raise SystemExit("stored results differ")
    else:
        RESULT.write_bytes(data.encode("utf-8"))
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
