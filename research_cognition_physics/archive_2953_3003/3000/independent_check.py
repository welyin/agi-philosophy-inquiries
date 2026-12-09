"""Independent Dicke embedding, arbitrary complex writing axis, Bell reference and reuse."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
X = np.array([[0,1],[1,0]],complex)
Y = np.array([[0,-1j],[1j,0]],complex)
I2 = np.eye(2)


def dicke(n):
    out = np.zeros((2**n,n+1))
    for word in range(2**n):
        weight = word.bit_count()
        out[word,weight] = 1/np.sqrt(math.comb(n,weight))
    return out


def physical_gate(n):
    d = dicke(n)
    sym = dicke(n+1)
    frame = np.kron(I2,d)
    m = frame.T @ sym
    p = m @ m.T
    # Independent check from individually exchanging the incoming spin with each physical spin.
    xx = np.zeros_like(p)
    for bit in range(n):
        permutation = np.arange(2**(n+1))
        flip = ((permutation >> bit) ^ (permutation >> n)) & 1
        permuted = permutation ^ (flip << bit) ^ (flip << n)
        xx += frame.T @ frame[permuted]
    np.testing.assert_allclose((np.eye(len(p))+xx)/(n+1),p,atol=2e-14)
    l = np.eye(len(p))+(1j-1)*p
    return d, l


def split_output(l, incoming, reference):
    joint = l @ np.kron(incoming,reference) @ l.conj().T
    joint = joint.reshape(2,len(reference),2,len(reference))
    return np.trace(joint,axis1=1,axis2=3), np.trace(joint,axis1=0,axis2=2)


def run(n, phi):
    d,l = physical_gate(n)
    b = np.array([.5,np.sqrt(3)*np.exp(1j*phi)/2])
    perp = np.array([-b[1].conjugate(),b[0]])
    basis = np.column_stack((perp,b))
    rot = np.array([[1.]])
    for _ in range(n):
        rot = np.kron(rot,basis)
    frame = d.T @ rot @ d
    projector = np.outer(b,b.conj())
    target = I2+(1j-1)*projector
    bell = np.einsum("ij,jkil->kl",target.conj().T,l.reshape(2,n+1,2,n+1))/2
    j = np.arange(n+1)
    amps = ((2*j+1)+1j)/(2*(n+1))
    np.testing.assert_allclose(bell,frame @ np.diag(amps) @ frame.conj().T,atol=3e-14)
    scores = abs(amps)**2
    up = 2*(n-j)*(j+1)/(n+1)**2
    rho = np.zeros((n+1,n+1),complex)
    rho[0,0] = 1
    predicted = np.array([math.comb(n,k)*(.25**k)*(.75**(n-k)) for k in j])
    cases = {}
    for k in range(31):
        pop = np.diag(frame.conj().T @ rho @ frame).real
        np.testing.assert_allclose(pop,predicted,atol=2e-13)
        if k in (0,4,12,30):
            _,after = split_output(l,I2/2,rho)
            meanj = j @ pop
            afterj = float(j @ np.diag(frame.conj().T @ after @ frame).real)
            assert abs(afterj-n/2-(1-2/(n+1)**2)*(meanj-n/2)) < 2e-12
            f = float(np.trace(bell @ rho @ bell.conj().T).real)
            double = float(np.trace((bell @ bell) @ rho @ (bell @ bell).conj().T).real)
            second = float(np.trace(bell @ after @ bell.conj().T).real)
            assert abs(f-pop @ scores)+abs(double-pop @ (scores**2))<2e-12
            incoming0 = np.diag([1.,0.])
            out,_ = split_output(l,incoming0,rho)
            cases[str(k)] = {"mean_number_parallel_b":float(meanj),"prob_all_parallel_b":float(pop[-1]),
                "bell_pass_first":f,"bell_pass_second_unconditional":second,
                "two_bell_passes_one_reference":double,"two_bell_passes_fresh_references":f*f,
                "two_read_covariance":double-f*second,"delta_reference_b_count_after_bell":afterj-meanj,
                "fixed_lab_output_XY_when_input_z0":[float(np.trace(ob @ out).real) for ob in (X,Y)]}
        if k<30:
            _,rho = split_output(l,projector,rho)
            pushed = predicted*up
            predicted = predicted-pushed+np.r_[0.,pushed[:-1]]
    return cases


def calculate():
    return {f"N{n}_phi_{sign}pi5":run(n,sign*np.pi/5) for n in (4,8) for sign in (-1,1)}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,atol=2e-11,rtol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calculate()
    target=HERE/"independent_results.json"
    if args.write:
        with target.open("x",encoding="utf-8") as f:
            json.dump(out,f,allow_nan=False,indent=2)
            f.write("\n")
    else:
        compare(out,json.loads(target.read_text(encoding="utf-8")))
        print("3000 independent: coherent nonorthogonal writing, old Bell partners and finite program reuse passed")
