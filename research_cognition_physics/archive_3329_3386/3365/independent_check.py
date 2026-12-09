"""Two longitudinal magnetization ports in the four-cell microscopic periodic ring."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
N, G, D, OMEGA = 4, .1, .04, .032
TIMES = [20., 60., 100.]
CONFIG = list(itertools.product(range(6), repeat=N))
INDEX = {s:i for i,s in enumerate(CONFIG)}
MAT = np.array(CONFIG)//2
ETA = 1-2*(np.array(CONFIG)%2)
Z = np.array([1, -1, 0])[MAT]


def orbit_basis(translation, inversion):
    seen = set()
    cols = []
    for s in CONFIG:
        if s in seen:
            continue
        inv = tuple((1-a//2 if a//2 < 2 else 2)*2+1-a%2 for a in s)
        weights = {}
        for state, sign in [(s,1),(inv,inversion)]:
            for j in range(N):
                r = state[j:] + state[:j]
                weights[r] = weights.get(r,0) + sign*translation**j
                seen.add(r)
        norm = math.sqrt(sum(w*w for w in weights.values()))
        if norm:
            col = np.zeros(len(CONFIG))
            for r,w in weights.items():
                col[INDEX[r]] = w/norm
            cols.append(col)
    return np.column_stack(cols)


def hamiltonian(U):
    # Each local index is (AB,BA,D+) x (eta=+1,-1).
    v = .5*math.sqrt(G*(U+G))
    diag = U*(MAT==2).sum(axis=1) - D*(ETA*(Z+np.roll(Z,-1,axis=1))).sum(axis=1)
    h = np.diag(diag)
    for i,s in enumerate(CONFIG):
        for j,u in enumerate(s):
            bit, val = u%2,u//2
            def neighbor(target):
                return INDEX[s[:j]+(target,)+s[j+1:]]
            h[i,neighbor(2*val+1-bit)] = -OMEGA
            for other in ([0,1] if val==2 else [2]):
                h[i,neighbor(2*other+bit)] = -math.sqrt(2)*v
    assert np.array_equal(h,h.T)
    return h


def sector(h,t,p):
    basis = orbit_basis(t,p)
    energy,vec = np.linalg.eigh(basis.T @ (h @ basis))
    return energy,basis @ vec


def analyze(U):
    h = hamiltonian(U)
    vals,even_states = sector(h,1,1)
    ground = even_states[:,0]
    eg = vals[0]
    output = {"U":U, "v":.5*math.sqrt(G*(U+G)),"ground_energy":eg}
    for name,t in [("uniform",1),("alternating",-1)]:
        en,states = sector(h,t,-1)
        gap = en-eg
        sign = t**np.arange(N)/math.sqrt(N)
        diag = np.column_stack((Z @ sign, ETA @ sign))
        kicked = ground[:,None]*diag
        matrix = states.T @ kicked
        static = 2*matrix.T @ (matrix/gap[:,None])
        oscillator_sum = matrix.T @ (gap[:,None]*matrix)
        f_direct = kicked.T @ ((h-eg*np.eye(len(h))) @ kicked)
        assert np.max(abs(matrix.T @ matrix-kicked.T @ kicked)) < 1e-10
        assert np.max(abs(oscillator_sum-f_direct)) < 1e-10
        # Group complete degenerate eigenspaces before comparing line strengths.
        lines = []
        start = 0
        for stop in range(1,len(gap)+1):
            if stop<len(gap) and abs(gap[stop]-gap[start]) < 1e-8:
                continue
            m = matrix[start:stop]
            w = m.T @ m
            if w.trace() > 1e-12:
                lines.append(dict(gap=float(gap[start]), weight_Z=w[0,0], weight_eta=w[1,1],
                                  cross=w[0,1], weight_plus=(w[0,0]+w[1,1]+2*w[0,1])/2,
                                  weight_minus=(w[0,0]+w[1,1]-2*w[0,1])/2))
            start = stop
        if name=="uniform":
            cancel_ratio = lines[0]["cross"]/lines[0]["weight_eta"]
            output["calibrated_eta_coefficient"] = cancel_ratio
        dark = np.array([1.,-cancel_ratio])/math.sqrt(1+cancel_ratio**2)
        for row in lines:
            row["calibrated_difference"] = ((row["weight_Z"]+cancel_ratio**2*row["weight_eta"]
                                              -2*cancel_ratio*row["cross"])/(1+cancel_ratio**2))
        high = gap>U/2
        def moments(probe):
            amp2 = (matrix @ probe)**2
            return dict(zeroth=amp2.sum(), first=amp2 @ gap, static=2*sum(amp2/gap),
                        high_weight=amp2[high].sum(), high_first=(amp2[high] @ gap[high]))
        response = []
        for tm in TIMES:
            response.append(dict(t=tm, source_Z_read_eta=2*np.sum(matrix[:,0]*matrix[:,1]*np.sin(gap*tm)),
                                 source_cancel_read_Z=2*np.sum((matrix@dark)*matrix[:,0]*np.sin(gap*tm))))
        output[name] = dict(low_lines=lines[:4], dominant_high=max((l for l in lines if l["gap"]>U/2),
                            key=lambda l:l["weight_Z"]), static_matrix=static.tolist(),
                            equal_time=(matrix.T @ matrix).tolist(), oscillator_sum=oscillator_sum.tolist(),
                            probe_Z=moments(np.array([1.,0.])),probe_eta=moments(np.array([0.,1.])),
                            plus=moments(np.array([1.,1.])/math.sqrt(2)),
                            minus=moments(np.array([1.,-1.])/math.sqrt(2)),
                            calibrated_difference=moments(dark),response=response)
        if name=="uniform":
            area = .1
            results = {}
            for label,sign_eta in [("plus",1),("minus",-1)]:
                port = (diag[:,0]+sign_eta*diag[:,1])/math.sqrt(2)
                launched = np.exp(1j*area*port)*ground
                work = float(np.vdot(launched,h@launched).real-eg)
                amp_even, amp_odd = even_states.T @ launched, states.T @ launched
                readings = []
                for tm in TIMES:
                    evolved = (even_states @ (np.exp(-1j*(vals-eg)*tm)*amp_even)
                               +states @ (np.exp(-1j*gap*tm)*amp_odd))
                    prob = abs(evolved)**2
                    assert abs(np.sum(prob)-1) < 1e-10
                    readings.append(dict(t=tm,Z=prob@diag[:,0],eta=prob@diag[:,1],
                                         own_port=prob@port))
                results[label] = dict(work=work,readings=readings)
            assert abs(results["plus"]["work"]-results["minus"]["work"]) < 1e-11
            output["finite_marked_kick"] = dict(area=area,**results)
    return output


def calc():
    return dict(inputs=dict(cells=N,G=G,d=D,Omega=OMEGA, times=TIMES,
                            order="AB, BA, D+, with eta=+ or - on every link"),
                original=analyze(9.9), larger_U_matched_local_gap=analyze(99.9))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=2e-7,abs_tol=3e-9),(a,b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = calc()
    dest = HERE/"independent_results.json"
    if args.check:
        compare(data,json.loads(dest.read_text(encoding="utf-8")))
        print("3365 two-source finite-ring spectra, cross response and full sum rules passed")
    else:
        dest.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
