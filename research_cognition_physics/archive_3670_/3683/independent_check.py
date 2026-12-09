"""Use sine momenta, spinor frames and literal occupation-word operators."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def generators():
    al = np.zeros((3,8,8),dtype=complex)
    et = al.copy()
    beta = np.zeros((8,8))
    for word in range(8):
        bits = [(word >> (2-j)) & 1 for j in range(3)]
        beta[word,word] = (-1)**sum(bits)
        for j,bit in enumerate(bits):
            dest = word ^ (1 << (2-j))
            al[j,dest,word] = (-1)**sum(bits[:j])
            et[j,dest,word] = 1j*(1-2*bit)*al[j,dest,word]
    return al, et, beta


def compute():
    cfg = read(HERE/"inputs.json")
    matter = read(HERE/cfg["spectrum"])
    weak = read(HERE/cfg["construction"])
    masses = np.array(weak["mass_MeV"])
    b = matter["minimum_hopping_MeV"]
    al,et,bt = generators()
    eye = np.eye(8)
    ordinary = (eye+1j*et[0]@et[1])/2
    chirality = -1j*al[0]@al[1]@al[2]
    vector = math.sqrt(2)*cfg["ordinary_mu_vector_per_sqrt2"]
    axial = math.sqrt(2)*cfg["ordinary_mu_axial_per_sqrt2"]
    vertices = []
    for w in weak["weight_endpoints"]:
        light = ordinary@(vector*eye-axial*chirality) + (eye-ordinary)*math.sqrt(w[0])
        couplings = [light]+[math.sqrt(wi/2)*eye for wi in w[1:]]
        vertices.append([(al[0]-1j*al[1])@g for g in couplings])
    z,wz = np.polynomial.legendre.leggauss(10)
    ph = 2*np.pi*np.arange(16)/16
    xy = np.sqrt(1-z[:,None]**2)
    nx,ny,nz = np.broadcast_arrays(xy*np.cos(ph),xy*np.sin(ph),z[:,None])
    sphere = np.stack((nx,ny,nz),axis=-1).reshape(-1,3)
    weights = np.repeat(wz/32,16)
    assert abs(weights.sum()-1)<1e-14
    results = []
    for energy in [cfg["calibration_cm_MeV"], *cfg["low_window_MeV"],cfg["holdout_cm_MeV"]]:
        E = energy/2
        outputs = np.zeros(2)
        reference = np.zeros(2)
        for j,m in enumerate(masses):
            if E <= m:
                continue
            speed = math.sqrt(1-(m/E)**2)
            xi = sphere*speed*E
            u = xi/(2*b)
            cos = np.sqrt(1-u**2)
            jac = 1/np.prod(cos,axis=1)
            kinetic = np.einsum("ni,ijk->njk",xi*cos,al)+np.einsum("ni,ijk->njk",xi*u,et)
            # The unitary interwines the rest eigenspaces with the full band's eigenspaces.
            unitary = ((E+m)*eye+kinetic@bt)/math.sqrt(2*E*(E+m))
            pos = unitary[:,:,np.diag(bt)>0]
            neg = unitary[:,:,np.diag(bt)<0]
            for i,vertex in enumerate(vertices):
                channel = pos.conj().transpose(0,2,1)@vertex[j]@neg
                strength = np.sum(abs(channel)**2,axis=(1,2))
                outputs[i] += (3/8)*speed*np.sum(weights*jac*strength)
                wi = weak["weight_endpoints"][i][j]
                vecweight = wi+(vector**2 if j==0 else 0)
                reference[i] += vecweight*speed*(3-speed**2)/2
                if j==0:
                    reference[i] += axial**2*speed**3
        assert np.max(abs(outputs-reference))<5e-6
        results.append({"energy_MeV":energy,"full_counts":outputs.tolist(),
                        "analytic_soft_counts":reference.tolist()})
    assert abs(np.diff(results[0]["full_counts"])[0])<1e-7
    assert min(r["full_counts"][0]-r["full_counts"][1] for r in results[1:])>1.0
    return {"energy_samples":results}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=compute()
    if args.check:
        old=read(HERE/"independent_results.json")
        assert len(old["energy_samples"])==len(out["energy_samples"])
        for row,ref in zip(out["energy_samples"],old["energy_samples"]):
            assert row.keys()==ref.keys()
            for key in row:
                np.testing.assert_allclose(row[key],ref[key],rtol=1e-12,atol=1e-14)
        print("3683 independent spin frames and total rates verified")
    else:
        print(json.dumps(out,indent=2))
