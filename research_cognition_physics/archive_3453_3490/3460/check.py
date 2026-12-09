"""Number-resolved endpoint paths and full, Hermitian Bloch poles of a dimer relay."""
import argparse
import cmath
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
THETA = json.loads((HERE/P["band_file"]).read_text(encoding="utf-8"))[-1]["root"]["angle"]
DELTA, G, H = (P[k] for k in ("dimer", "endpoint", "center"))
SIGMA = [np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
IDENT = np.eye(2)
WEIGHT = 6*(math.cos(THETA)+math.sin(THETA))


def paths(m):
    for i in range(m+1):
        for j in range(m-i+1):
            for k in range(m-i-j+1):
                yield (i,j,k,m-i-j-k)


def condensate(m, u, banks=False):
    values = {}
    for x in paths(m):
        if banks and x[0]+x[2] != m//2:
            continue
        factorial = (math.factorial(m//2)**2 if banks else math.factorial(m))
        scale = math.sqrt(factorial/math.prod(math.factorial(v) for v in x))
        values[x] = scale*math.prod(a**v for a,v in zip(u,x))
    assert abs(norm2(values)-1)<1e-12
    return values


def norm2(state):
    return sum(abs(a)**2 for a in state.values())


def act(state, coeff, create=False):
    out = {}
    for x,amp in state.items():
        for j,c in enumerate(coeff):
            if not c or (not create and not x[j]):
                continue
            key = list(x)
            key[j] += 1 if create else -1
            val = np.conj(c)*math.sqrt(key[j]) if create else c*math.sqrt(x[j])
            key = tuple(key)
            out[key] = out.get(key,0)+amp*val
    return out


def pump_test(n_left,banks,signs,phase=0.):
    m=P["finite_pump_number"]
    n_right=math.sqrt(2-n_left*n_left)
    u=np.array([1,n_left,1,n_right])/2
    state=condensate(m,u*(math.sqrt(2) if banks else 1),banks)
    scale=math.sqrt(m)
    ops=[np.array([1,signs[0]*cmath.exp(1j*phase),0,0])/scale,
         np.array([0,1,0,1])/scale,
         np.array([0,0,1,signs[1]*cmath.exp(1j*phase)])/scale]
    after=state
    for op in ops:
        after=act(after,op)
    prob=norm2(after)
    if not banks:
        target=condensate(m-3,u)
        reference=math.sqrt((1-1/m)*(1-2/m))*math.prod(math.sqrt(m)*(op@u) for op in ops)
        error=sum(abs(after.get(k,0)-reference*a)**2 for k,a in target.items())
        assert error<1e-24
    ret=after
    for op in reversed(ops):
        ret=act(ret,op,True)
    assert abs(sum(np.conj(a)*ret.get(k,0) for k,a in state.items())-prob)<1e-13
    return {"forward_transfer_strength":prob,"reverse_product_orthogonal_norm_squared":
            max(0.,norm2(ret)-prob**2)}


def endpoint(n,s,phase):
    return (1+s*n*cmath.exp(1j*phase))/2


def bridge(n):
    h=np.zeros((4,4))
    for a,g in enumerate((DELTA,H*n,DELTA)):
        h[a,a+1]=h[a+1,a]=g
    return h


def bloch(n,s,phase,k):
    # A/B and four bridge sites for each of the twelve oriented odd bonds; two orbitals per site.
    amp=endpoint(n,s,phase)
    matrix=np.zeros((100,100),complex)
    def connect(a,b,hop):
        ia,ib=slice(2*a,2*a+2),slice(2*b,2*b+2)
        matrix[ib,ia]+=hop
        matrix[ia,ib]+=hop.conj().T
    row=2
    for axis,pauli in enumerate(SIGMA):
        for distance,w in ((1,math.cos(THETA)),(3,-math.sin(THETA))):
            for direction in (-1,1):
                offset=distance*direction
                gain=G*math.sqrt(abs(w))*amp
                link=-1j*direction*math.copysign(1.,w)*cmath.exp(1j*k[axis]*offset)*pauli
                connect(0,row,gain*IDENT)
                connect(row,row+1,DELTA*IDENT)
                connect(row+1,row+2,H*n*IDENT)
                connect(row+2,row+3,DELTA*IDENT)
                connect(row+3,1,gain*link)
                row+=4
    vals=np.linalg.eigvalsh(matrix)
    return float(vals[50])


def calc():
    reference=1+G**2*WEIGHT*(1+(H/DELTA)**2)/DELTA**2
    v0=2*(math.cos(THETA)-3*math.sin(THETA))
    rows=[]
    for n in P["clocks"]:
        for s,phase in ((1,0),(-1,0),(1,P["phase_error"]),(-1,P["phase_error"])):
            a=endpoint(n,s,phase)
            z=1+WEIGHT*G**2*abs(a)**2*(1+(H*n/DELTA)**2)/DELTA**2
            projected=n*abs(a)**2
            velocity=v0*G**2*H/DELTA**2*projected/z
            finite=bloch(n,s,phase,[.001,0,0])/.001
            assert abs(finite-velocity)<7e-11
            lines=[bloch(n,s,phase,k) for k in P["momenta"]]
            dn=.0001
            axial=P["momenta"][0]
            force=-(bloch(n+dn,s,phase,axial)-bloch(n-dn,s,phase,axial))/(4*dn*n)
            rows.append({"N":n,"port":s,"phase":phase,"bare_transfer":projected,
                         "cone_ratio_to_baseline":projected*reference/z,"cone_speed":velocity,
                         "endpoint_residue":1/z,"finite_momentum_lines":lines,
                         "positive_band_force_on_uniform_y":force})
    # Resolve the self/cross response on a single real bridge without the orbital weight.
    n=P["clocks"][-1]
    width=G**2*abs(endpoint(n,1,0))**2
    energy_rows={}
    for w in (0.,P["response_frequency"],-P["response_frequency"]):
        response=width*np.linalg.inv(w*np.eye(4)-bridge(n))
        energy_rows[str(w)]={"diagonal":float(response[0,0]),"offdiagonal":float(response[3,0])}
    assert abs(energy_rows["0.0"]["offdiagonal"]-width*H*n/DELTA**2)<1e-15
    pump={}
    for n in (1.,P["nonuniform_clock_left"]):
        for bank in (False,True):
            for pair in ((1,1),(-1,-1),(1,-1)):
                pump[str((n,bank,pair))]=pump_test(n,bank,pair)
    n0_for_window=(12*max(G,H)*1e7/.01)**2
    return {"theta":THETA,"baseline_speed":v0*G**2*H/DELTA**2/reference,
            "uniform_projected_bloch":rows,"single_bridge_finite_energy":energy_rows,
            "finite_pump_operator_products":pump,
            "sufficient_reference_occupation_for_time_1e7_norm_error_0p01":n0_for_window}


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=4e-12,rel_tol=3e-7)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calc()
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert compare(data,json.loads(path.read_text(encoding="utf-8")))
        print("3460 OK: endpoint path records, finite Hermitian relays, calibrated 3D cones")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
