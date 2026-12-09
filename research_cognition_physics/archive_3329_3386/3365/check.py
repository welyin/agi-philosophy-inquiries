"""Material-derived staggered Ising interaction and finite-contact check."""
from pathlib import Path
import json
import math
import sys

import numpy as np

BASE = Path(__file__).resolve().parent


def source(c, delta):
    mean, t = c["source_mean"], c["ring_t"]
    total = (mean + delta)/(12*t)
    product = delta/(4*t)
    q = (total + math.sqrt(total**2-4*product))/2
    a, b = [4*math.acos(1-x) for x in (q, product/q)]
    axes = np.array([a,b,-a,-b])
    cost = lambda x: 2*t*(1-np.cos(x/4))
    singles = sum(cost(axes))
    doubles = sum(cost(axes[i]+axes[j]) for i in range(4) for j in range(i))
    raw = np.array([3*singles, singles+doubles])
    np.testing.assert_allclose(raw,[mean+delta,mean-delta],atol=3e-13)
    assert a+b < math.pi
    return {"a":a,"b":b,"raw_packet_energies":raw.tolist()}


def low_levels(c, U, projected, d):
    cells, gap, omega = c["cells"], c["onsite_gap"], c["source_tunneling"]
    base = 2 if projected else 3
    shape = (base,2)*cells
    states = np.array(np.unravel_index(np.arange(math.prod(shape)),shape))
    z = np.choose(states[::2],[1.,-1.,0.] if base==3 else [1.,-1.])
    spins = 1.-2*states[1::2]
    diagonal = -d*np.sum(spins*(z+np.roll(z,-1,axis=0)),axis=0)
    if not projected:
        diagonal += U*np.sum(states[::2]==2,axis=0) + gap*cells/2
    mat = np.diag(diagonal)
    indices = np.arange(len(diagonal))
    v = math.sqrt(gap*(U+gap))/2
    for site in range(2*cells):
        stride = math.prod(shape[site+1:])
        loc = states[site]
        if site%2 or projected:
            amplitude = -omega if site%2 else -gap/2
            mat[indices,indices+(1-2*loc)*stride] = amplitude
        else:
            ids = indices[loc!=2]
            dest = ids+(2-loc[ids])*stride
            mat[ids,dest] = mat[dest,ids] = -math.sqrt(2)*v
    return np.linalg.eigvalsh(mat)[:c["compare_low_levels"]]


def bands(g, omega, d, k):
    hopping = np.array([[g,-d*np.exp(-1j*k)],[-d,omega]])
    return np.sort(2*np.linalg.svd(hopping,compute_uv=False))


def evaluate(c):
    gap, omega, d = c["onsite_gap"],c["source_tunneling"],c["contrast_amplitude"]
    g, cells = gap/2,c["cells"]
    assert math.isclose(g*omega,d*d,rel_tol=1e-13)
    angles = [source(c,c["contrast_center"]+sgn*d) for sgn in [-1,1]]
    limit = low_levels(c,10,True,d)
    rows = []
    for U in c["contact_energies"]:
        p = gap/(U+2*gap)
        deff = d*math.sqrt(1-p)
        exact = low_levels(c,U,False,d)
        projected = low_levels(c,U,True,deff)
        upper = cells*(g+omega+2*d)
        bottom_excluded = U+3*g-(cells-1)*g-cells*(omega+2*d)
        bound = 4*cells*d*d*p/(bottom_excluded-upper)
        diff = projected-exact
        assert min(diff)>-1e-10 and max(diff)<bound
        rows.append({"U":U,"v":math.sqrt(gap*(U+gap))/2,"p_D":p,"d_projected":deff,
                     "four_cell_full_low_energies":exact.tolist(),
                     "full_finite_first_gap":exact[1]-exact[0],
                     "projection_max_error_first_eight":max(diff),"all_low_eigenvalue_bound":bound,
                     "projected_infinite_gap":bands(g,omega,deff,0)[0],
                     "first_gap_difference_from_limiting_ring":(exact[1]-exact[0])-(limit[1]-limit[0])})
    return {"contrast_settings":angles,"zero_source_soft_velocity_per_cell":2*d*d/(g+omega),
            "limiting_upper_gap":2*(g+omega),"limiting_periodic_first_gap":limit[1]-limit[0],
            "finite_momentum_bands":{str(k):bands(g,omega,d,k).tolist() for k in c["heldout_wave_numbers"]},
            "detuned_limiting_gaps":{str(rel):bands(g,omega,rel*d,0)[0] for rel in c["contrast_detunings"]},
            "contact_comparison":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=4e-12,rtol=1e-9)


if __name__=="__main__":
    value = evaluate(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    path = BASE/"results.json"
    if "--check" in sys.argv:
        compare(value,json.loads(path.read_text(encoding="utf8")))
        print("3365 physical contrast, two-band velocity and finite-contact levels verified")
    else:
        path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")
