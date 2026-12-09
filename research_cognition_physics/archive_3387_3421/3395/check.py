"""Full compact three-layer tube, ordinary vertex minors and periodic tensor quadrature."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
K=CFG["kappa"]
N=CFG["flavors"]
ZERO=(0,)*7
ALL=(1<<12)-1


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def setup():
    graph=[{} for _ in range(12)]
    def edge(a,b,chord=None):
        m=tuple(int(i==chord) for i in range(7))
        graph[a][b]=m
        graph[b][a]=tuple(-i for i in m)
    for level in range(3):
        for j in range(4):
            edge(4*level+j,4*level+(j+1)%4,level if j==3 else None)
    for level in range(2):
        for j in CFG["time_columns"]:
            edge(4*level+j,4*level+4+j,2+2*level+j if j else None)

    def paths(src,mask,endpoint):
        def search(pos,used,angle):
            if pos==endpoint and used!=(1<<src):
                yield used,angle
                return
            for nxt,m in graph[pos].items():
                if mask>>nxt&1 and not used>>nxt&1:
                    yield from search(nxt,used|1<<nxt,add(angle,m))
        return search(src,1<<src,ZERO)

    @lru_cache(maxsize=None)
    def minor(mask):
        if not mask:
            return {ZERO:1.}
        src=(mask&-mask).bit_length()-1
        rest=mask^(1<<src)
        total=defaultdict(float,minor(rest))
        for nxt,reverse in graph[src].items():
            if not rest>>nxt&1:
                continue
            for used,angle in paths(src,mask,nxt):
                length=used.bit_count()
                phase=add(angle,graph[nxt][src])
                for m,v in minor(mask^used).items():
                    total[add(phase,m)]-=K**length*v
        return dict(total)

    def cofactor(src,end):
        total=defaultdict(float)
        for used,angle in paths(src,ALL,end):
            for m,v in minor(ALL^used).items():
                total[add(angle,m)]+=K**(used.bit_count()-1)*v
        return dict(total)

    def diag(src):
        return minor(ALL^(1<<src))
    return graph,[minor(ALL),cofactor(0,2),cofactor(0,4),cofactor(0,8),diag(0),diag(2)]


def validate(graph,polynomials):
    a=np.array([.78,-1.35,2.1,-.42,.64,-2.31,1.78])
    mat=np.eye(12,dtype=complex)
    for src,neighbors in enumerate(graph):
        for dst,m in neighbors.items():
            mat[src,dst]=-K*np.exp(1j*(a@m))
    det=np.linalg.det(mat).real
    g=np.linalg.inv(mat)
    values=[sum(v*np.exp(1j*(a@m)) for m,v in p.items())/det for p in polynomials]
    assert np.max(np.abs(np.array(values)-[1,g[0,2],g[0,4],g[0,8],g[0,0],g[2,2]]))<2e-14


def integrate(order, polys):
    # Outer FFT over three spatial face angles. Each remaining function has
    # at most three Fourier modes in each of the four column angles.
    angles=np.unravel_index(np.arange(order**3),(order,)*3)
    faces=np.exp(2j*math.pi*np.array(angles).T/order)
    compact=[]
    for poly in polys:
        buf=np.zeros((order,order,order,3,3,3,3),complex)
        for m,w in poly.items():
            assert max(abs(i) for i in m)<=1
            buf[tuple(i%order for i in m[:3])+tuple(i+1 for i in m[3:])]+=w
        value=np.fft.ifftn(buf,axes=(0,1,2))*order**3
        compact.append(value.reshape((order**3,3,3,3,3)))
    # Exact trigonometric interpolation of these low-degree polynomials.
    phase=np.exp(2j*math.pi*np.arange(order)[:,None]*np.array([-1,0,1])/order)
    def evaluate(a):
        for j in (1,2,3,4):
            a=np.moveaxis(np.moveaxis(a,j,-1)@phase.T,-1,j)
        return a.reshape((len(a),-1))
    h=CFG["relative_source"]
    sums=np.zeros(17)
    for start in range(0,len(faces),12):
        cut=slice(start,start+12)
        f0,f1,f2=[v[:,None] for v in faces[cut].T]
        det=evaluate(compact[0][cut]).real
        density=np.exp(-N*np.log(det/polys[0][ZERO]))
        d=evaluate(compact[1][cut])/det
        g00=evaluate(compact[4][cut]).real/det
        g22=evaluate(compact[5][cut]).real/det
        # Average the two opposite source signs analytically before summing.
        base=1-h*h*(g00*g22-abs(d)**2)/4
        denom=base**2-(h*d.imag)**2
        even=base/denom
        odd=d.imag/denom
        tag_imag_second=(g00*g22+abs(d)**2-2*(d**2).real)/2
        readings=[1,f0.imag*f1.imag,f0.imag*f2.imag,d.imag*f1.imag,d.imag*f2.imag,
                  (d*f0).imag*f2.imag,evaluate(compact[2][cut]).real/det,
                  evaluate(compact[3][cut]).real/det,even,odd*f1.imag,odd*f2.imag,d.real,
                  f1.imag**2,f2.imag**2*tag_imag_second,(f0.imag*f2.imag)**2,
                  d.imag*np.sinh(h*f2.imag)/h,np.cosh(h*f2.imag)]
        sums += [np.sum(density*r) for r in readings]
    c01,c02,c11=sums[1]/sums[0],sums[2]/sums[0],sums[12]/sums[0]
    return {"flux01":c01,"flux02":c02,"middle_flux_variance":c11,
            "two_interval_linear_one_flux_prediction":c01*c01/c11,
            "readout_fraction_of_two_interval_covariance":c01*c01/(c11*c02),
            "single_tag_flux2_product_variance":sums[13]/sums[0]-(sums[4]/sums[0])**2,
            "two_interval_flux_product_variance":sums[14]/sums[0]-c02*c02,
            "reverse_finite_flux_load_tag_over_h":sums[15]/sums[16],
            "straight_arm_flux1":sums[3]/sums[0],"straight_arm_flux2":sums[4]/sums[0],
            "unwired_arm_flux2":sums[5]/sums[0],"charge_time1":sums[6]/sums[0],
            "charge_time2":sums[7]/sums[0],"finite_tag_load_flux1_over_h":sums[9]/sums[8],
            "finite_tag_load_flux2_over_h":sums[10]/sums[8],"charge_spatial_diagonal":sums[11]/sums[0]}


def run():
    graph,polys=setup()
    validate(graph,polys)
    records=[]
    for order in CFG["tensor_orders"]:
        records.append({"order":order,"points":order**7,"estimates":integrate(order,polys)})
    last=records[-1]["estimates"]
    assert last["flux02"]>last["two_interval_linear_one_flux_prediction"]>0
    assert last["straight_arm_flux2"]<0 and abs(last["unwired_arm_flux2"])<1e-12
    return {"rules":records,"fourier_terms_per_polynomial":[len(p) for p in polys]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-11),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    path=HERE/"results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3395 three-layer finite compact charge, flux and reciprocal tagged source verified")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
