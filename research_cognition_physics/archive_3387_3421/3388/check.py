"""Link integration, uniform perimeter estimates, and flavor contractions."""
import argparse
import cmath
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
K = P["kappa"]


def bessel(m,x):
    term = (x/2)**m / math.factorial(m)
    value = term
    for j in range(1,400):
        term *= (x/2)**2 / (j*(j+m))
        value += term
        if term < 1e-17*value:
            return value
    raise ArithmeticError("Bessel series did not converge")


def harmonic(m,x):
    return bessel(m,x)/bessel(0,x)


def perimeter():
    cov = 1/(1-8*K)
    a2 = P["perimeter_lower_radius_squared"]
    lo = math.exp(-a2)*harmonic(1,2*K*a2)
    q = harmonic(1,16*K*cov)
    tail = 1-math.log(2)
    return dict(lower_base=lo,upper_first_decay=-.5*math.log(q),upper_tail_decay=tail,
                examples=[dict(length=n,lower=lo**n,upper=min(1,q**(n/2)+math.exp(-tail*n)))
                          for n in P["loop_lengths"]])


def square():
    # Four-site isolated cycle, scalar determinant from the twisted adjacency spectrum.
    count=P["single_square_quadrature"]
    samples=[]
    for i in range(count):
        phi=2*math.pi*i/count
        det=math.prod(1-2*K*math.cos((phi+2*math.pi*j)/4) for j in range(4))
        samples.append((phi,1/det))
    constant=1-4*K**2+2*K**4
    b=2*K**4
    r=b/(constant+math.sqrt(constant**2-b*b))
    z=sum(w for _,w in samples)
    mean=sum(w*math.cos(phi) for phi,w in samples)/z
    variance=sum(w*math.sin(phi)**2 for phi,w in samples)/z
    assert abs(mean-r)<2e-14 and abs(variance-(1-r*r)/2)<2e-14
    return dict(wilson=r,sine_variance=variance,angular_quadrature_wilson=mean)


def wick_value(links,nflavor):
    # Every incoming phi color at a vertex contracts with one outgoing phi*.
    # A closed succession of identifications has nflavor free choices.
    nvertex=8
    incoming=[[] for _ in range(nvertex)]
    outgoing=[[] for _ in range(nvertex)]
    for i,(a,b) in enumerate(links):
        outgoing[a].append(i)
        incoming[b].append(i)
    choices=[list(itertools.permutations(ids)) for ids in outgoing]
    total=0
    for orders in itertools.product(*choices):
        following={}
        for v,order in enumerate(orders):
            following.update(zip(incoming[v],order))
        visited=set()
        cycles=0
        for edge in range(len(links)):
            if edge in visited:
                continue
            cycles+=1
            while edge not in visited:
                visited.add(edge)
                edge=following[edge]
        total+=nflavor**cycles
    return total


def two_sines(vertical,nflavor):
    base=[(i,(i+1)%4) for i in range(4)]
    top=[(a+4,b+4) for a,b in base]
    bridges=[edge for j in vertical for edge in [(j,j+4),(j+4,j)]]
    same=wick_value(base+top+bridges,nflavor)
    opposite=wick_value(base+[(b,a) for a,b in top]+bridges,nflavor)
    return (opposite-same)//2


def parallel_faces():
    out={}
    for n in P["flavor_counts"]:
        coefficients=[]
        for r in range(4):
            factors=[two_sines(sub,n) for sub in itertools.combinations(range(4),r)]
            coefficients.append(sum(factors))
        assert coefficients[:3]==[0,0,0]
        assert coefficients[3]==2*n*(n*n-1)
        out[str(n)]=dict(Wick_coefficients_0_to_3_distinct_verticals=coefficients,
                         formal_leading_term_at_registered_kappa=coefficients[3]*K**14)
    return out


def run():
    x=2*K*P["conditional_face_radius"]**2
    v=harmonic(1,x)
    v2=harmonic(2,x)
    # A complex two-component internal orientation at each of four actual vertices.
    rays=[]
    for a,b,c,d in P["conditional_two_flavor_rays"]:
        row=[complex(a,b),complex(c,d)]
        norm=math.sqrt(sum(abs(t)**2 for t in row))
        rays.append([t/norm for t in row])
    contractions=[sum(a.conjugate()*b for a,b in zip(z,w))
                  for z,w in zip(rays,rays[1:]+rays[:1])]
    phase=cmath.phase(math.prod(contractions))
    sinmean=-math.sin(phase)*math.prod(harmonic(1,2*K*abs(t)) for t in contractions)
    assert abs(phase-math.pi/4)<1e-14
    return dict(flat_action_plaquette_lower_coefficient=2*K**4,perimeter=perimeter(),
                conditional_unit_radii=dict(wilson=v**4,sine_variance=(1-v2**4)/2,
                    cooriented_coplanar_shared_edge_sines=-(1-v2)*v**6/2,
                    separated_sines=0.0),single_isolated_square=square(),
                fixed_two_flavor_frame=dict(bargmann_phase=phase,conditional_sine=sinmean),
                integral_parallel_faces=parallel_faces())


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for old,new in zip(a,b):
            compare(old,new)
    else:
        assert math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-16),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=run()
    path=HERE/"results.json"
    if args.check:
        compare(json.loads(path.read_text(encoding="utf8")),output)
        print("3388 OK")
    else:
        path.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")
