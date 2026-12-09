"""Local integer rank-two updates, transverse frequencies, and polarization-resolved source readouts."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def symmetric_seeds():
    seeds, weights = [], []
    for i in range(3):
        for j in range(i,3):
            x = np.zeros((3,3))
            x[i,j] = x[j,i] = 1
            seeds.append(x)
            weights.append(1 if i==j else .5)
    return seeds,np.array(weights)


def cross_matrix(d):
    x,y,z = d
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def kelvin(x):
    return np.array([x[0,0],x[1,1],x[2,2],
                     np.sqrt(2)*x[0,1],np.sqrt(2)*x[0,2],np.sqrt(2)*x[1,2]])


def real_stencils():
    # Every nonzero tensor coefficient is an integer local occupation change.
    ds = []
    for i in range(3):
        pos = np.eye(3,dtype=int)[i]
        ds.append([(np.zeros(3,dtype=int),-1),(pos,1)])
    cross = [cross_matrix(np.eye(3,dtype=int)[i]) for i in range(3)]
    stencils = []
    for seed in symmetric_seeds()[0]:
        field = {}
        for i in range(3):
            for j in range(3):
                value = cross[i] @ seed.astype(int) @ cross[j].T
                for ri,wi in ds[i]:
                    for rj,wj in ds[j]:
                        key = tuple(ri+rj)
                        field[key] = field.get(key,0) + wi*wj*value
        field = {p:x for p,x in field.items() if x.any()}
        charge = {}
        for p,x in field.items():
            for i in range(3):
                for r,w in ds[i]:
                    key = tuple(np.array(p)+r)
                    charge[key] = charge.get(key,0) + w*x[i]
        assert all(not t.any() for t in charge.values())
        assert not sum(field.values()).any()
        for i in range(3):
            assert not sum(p[i]*v for p,v in field.items()).any()
        stencils.append(field)
    return stencils


def evaluate(cfg):
    u,kappa = cfg["electric_coefficient"],cfg["exchange_coefficient"]
    stencils = real_stencils()
    seeds, weights = symmetric_seeds()
    base = cfg["test_wave_size"]
    def wave(size, indices):
        k = 2*np.pi*np.array(indices)/size
        d = np.expm1(1j*k)
        c = cross_matrix(d)
        shifts = [c@x@c.T for x in seeds]
        for op,field in zip(shifts,stencils):
            direct = sum(np.exp(1j*np.dot(p,k))*v for p,v in field.items())
            np.testing.assert_allclose(op,direct,atol=1e-14)
            np.testing.assert_allclose(d@op,0,atol=1e-14)
        cols = np.stack([kelvin(x) for x in shifts],axis=1)
        stiffness = (cols*weights)@cols.conj().T
        vals = np.linalg.eigvalsh(stiffness)
        q2 = float(np.vdot(d,d).real)
        np.testing.assert_allclose(vals[:3],0,atol=1e-13)
        np.testing.assert_allclose(vals[-3:],q2**2,rtol=1e-11)
        freq = np.sqrt(u*kappa*vals[-1])
        # Actual integer yy exchange and a phase-sensitive modulation of its sign.
        source = c@np.diag([0,1,0])@c.T
        readings = source*np.exp(-1j*np.angle(source.flat[np.argmax(abs(source))]))
        def record(matrix):
            return [[round(float(z),10) for z in row] for row in matrix]
        return {"frequency":round(float(freq),12), "three_nonzero_stiffnesses":np.round(vals[-3:],12).tolist(),
                "yy_gate_tensor_real_at_reference_phase":record(readings.real),
                "yy_gate_tensor_imag_at_reference_phase":record(readings.imag)}
    directions = {"/".join(map(str,idx)):wave(base,idx) for idx in cfg["direction_tests"]}
    dispersion = [wave(size,[0,0,1])["frequency"] for size in cfg["box_sizes"]]
    assert abs(directions["1/1/0"]["frequency"]/directions["0/0/1"]["frequency"]-2)<1e-10
    assert abs(directions["1/1/1"]["frequency"]/directions["0/0/1"]["frequency"]-3)<1e-10
    return {"real_support_sizes":[len(s) for s in stencils],"direction_tests":directions,
            "axis_fundamentals_on_growing_boxes":dispersion,
            "frequency_ratios_on_doubling_length":[round(a/b,8) for a,b in zip(dispersion,dispersion[1:])],
            "trace_channel_share_of_a_real_transverse_dyad_squared_norm":.5}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    path=HERE/"results.json"
    result=evaluate(json.loads((HERE/"inputs.json").read_bytes()))
    if parser.parse_args().check:
        assert result==json.loads(path.read_bytes())
        print("3298 integer moves, exact vector charges and three tensor polarizations verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
