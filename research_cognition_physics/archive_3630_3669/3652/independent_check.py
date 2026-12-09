import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

from math import pi, sqrt


def bisect(f, low, high):
    assert f(low) <= 0 <= f(high)
    for _ in range(72):
        mid = (low+high)/2
        if f(mid)<0:
            low=mid
        else:
            high=mid
    return (low+high)/2


def cone_rate(m, p, c, D, weight, nodes):
    # Positive-band spin average, no angular delta approximation.
    initial = np.hypot(m,c*p)
    def cosine(q):
        return q*(1+2*initial*D/c**2-D**2*q*q/c**2)/(2*p)
    end = bisect(lambda q:cosine(q)-1,0,2*p)
    x,w = np.polynomial.legendre.leggauss(nodes)
    q = end*(x+1)/2
    mu = cosine(q)
    qperp = q*np.sqrt(1-mu**2)
    final = initial-D*q*q
    initial4=np.tile(np.array([m,c*p,0.]),(len(q),1))
    final4=np.column_stack([q*0+m,c*(p-q*mu),-c*qperp])
    np.testing.assert_allclose(np.linalg.norm(final4,axis=1),final,atol=1e-12)
    vertex=initial4+final4
    vertex[:,0]=m
    ni=initial4/initial
    nf=final4/final[:,None]
    def dot(u,v):
        return np.sum(u*v,axis=-1)
    strength=((1-dot(ni,nf))*dot(vertex,vertex)+2*dot(ni,vertex)*dot(nf,vertex))/2
    measure=w*end/2*q*final/(c*c*p)*weight/(2*pi)*strength
    rate=np.sum(measure)
    return np.array([rate,measure@(D*q*q)/rate,measure@(q*mu)/rate,end])


def compute(cfg):
    stages={3417: "archive_3387_3421", 3454: "archive_3453_3490", 3455: "archive_3453_3490"}
    def read(round_id, filename="results.json"):
        return json.loads((HERE.parents[1]/stages[round_id]/str(round_id)/filename).read_bytes())
    c=read(3454)["soft_velocity"]
    kappa=read(3454)["kappa_y"]
    inputs=read(3455,"inputs.json")
    n0=inputs["n0"]
    j=inputs["Jn0"]
    D=sqrt(2*j*kappa)/n0
    assert abs(D-read(3455)["ideal_quadratic_coefficient"])<5e-12
    Z=sqrt(2*j/kappa)/(8*n0)
    rows=[]
    for m in sorted(read(3417)[-1]["root"]["masses"]):
        a=c*c/(2*m)
        for p in cfg["momenta"]:
            end=2*a*p/(a+D)
            rate=m*m*Z*end**2/(8*pi*a*p)
            heat=D*end**2/2
            impulse=a*p/(a+D)
            # Second integration: solid angle shell evaluated using the outgoing radius.
            # Parabolic conservation is linear in the cosine with the incoming direction.
            x,w=np.polynomial.legendre.leggauss(48)
            q=end*(1+x)/2
            mu=q/end
            shell=w*end*q/2
            tests=np.array([shell.sum()*Z*m*m/(4*pi*a*p),
                            shell@(D*q*q)/shell.sum(),shell@(q*mu)/shell.sum()])
            np.testing.assert_allclose(tests,[rate,heat,impulse],rtol=1e-13)
            exact=cone_rate(m,p,c,D,Z,32)
            np.testing.assert_allclose(exact,cone_rate(m,p,c,D,Z,96),rtol=1e-12)
            rows.append(dict(rest_energy=m,p=p,edge=end,leading_rate=rate,
                             uniform_wait_time=1/rate,mean_energy=heat,mean_longitudinal_recoil=impulse,
                             mean_fraction_kinetic=heat/(a*p*p),linewidth_to_max_exchange=rate/(D*end**2),
                             full_cone_density_vertex_rate=exact[0],cone_mean_energy=exact[1],
                             cone_mean_longitudinal_recoil=exact[2],cone_edge=exact[3]))
    return dict(pole_coefficient=D,lapse_residue=Z,rows=rows)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute({"momenta": [0.04, 0.08]})
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
