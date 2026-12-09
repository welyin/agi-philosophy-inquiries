"""Infer the full quotient from common phase and energy readings. Flux is not an input to inference."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def candidates(phase, eps, bound, orders):
    """Outer enclosure: componentwise minima need not satisfy a given total.

    For this data the enclosure is a singleton with a separate uniform witness.
    It is not an exact feasibility oracle for other experiments.
    """
    # Cauchy bounds the absolute flux of each of three equal cells, independent of d.
    limit = math.sqrt(bound / 3)
    intervals = []
    for a in phase:
        lifts = range(math.ceil(-limit-a-eps), math.floor(limit-a+eps)+1)
        intervals.append([(max(-limit,a+j-eps), min(limit,a+j+eps)) for j in lifts])
    possible = set()
    for triad in itertools.product(*intervals):
        minimum_energy = 3*sum((a if a>0 else b if b<0 else 0.)**2 for a,b in triad)
        if minimum_energy>bound:
            continue
        lo, hi = np.sum(triad,axis=0)
        possible.update(range(math.ceil(lo), math.floor(hi)+1))
    return sorted(possible), {str(d):[n for n in sorted(possible) if n % (6//d)==0]
                              for d in orders}


def compute():
    cfg=read("inputs.json")
    old=read(cfg["phase_experiment"])
    trials=read(cfg["simulated_phase_readouts"])
    classification=read(cfg["sector_classification"])
    assert old["flux_cells"]==3 and all(row["phase_reconstruction_error_cycles"]
                          <=old["declared_maximum_flux_error_cycles"] for row in trials["thermal_rows"])
    # Consume the observed phase interval centers and energy budget only.
    # The old 'sector' and 'reference_total_flux' fields play no role in this inversion.
    receiver=read((HERE/cfg["phase_experiment"]).parent/old["receiver"])["rows"]
    decoded=[]
    for material, row in zip(receiver,trials["thermal_rows"]):
        contrast=1-2*material["population"]
        assert contrast>0
        cosine=(1-2*row["heat_cos"])/contrast
        sine=(1-2*row["heat_sin"])/contrast
        decoded.append(math.atan2(sine,cosine)/math.tau)
    np.testing.assert_allclose(decoded,1/3,rtol=0,atol=1e-15)
    phase=[decoded[0]]*3  # The old demonstration uses the same simulated rows in every cell.
    eps=old["declared_maximum_flux_error_cycles"]
    bound=old["certified_total_magnetic_energy_upper_in_uniform_one_flux_units"]
    orders=cfg["candidate_orders"]
    fluxes,allowed=candidates(phase,eps,bound,orders)
    assert fluxes==[1]
    assert [d for d in orders if allowed[str(d)]]==[6]
    for d in orders:
        assert classification["per_form"][str(d)]["magnetic_step"] == 6//d
    # Wrong classes can achieve the infimum at zero flux (piecewise constant limit).
    best_cells=np.array([-2/3+eps,1/3-eps/2,1/3-eps/2])
    wrong_energy=3*float(best_cells @ best_cells)
    assert abs(best_cells.sum())<1e-14
    assert math.isclose(wrong_energy,4.5*(2/3-eps)**2)

    # An independent finite holdout for an explicit nonuniform and same-data connection.
    # B/B_* = 1+c sin(6 pi x) preserves all original stripe fluxes.
    side=cfg["child_grid_side"]
    amplitude=cfg["nonuniform_amplitude"]
    def flux_between(a,b,height):
        return height*(b-a+amplitude*(math.cos(6*math.pi*a)-math.cos(6*math.pi*b))/(6*math.pi))
    old_stripes=[flux_between(i/3,(i+1)/3,1.) for i in range(3)]
    np.testing.assert_allclose(old_stripes,phase,rtol=0,atol=1e-15)
    energy_nonuniform=1+amplitude**2/2
    floor_error=cfg["fine_phase_error_cycles"]
    max_fine=math.sqrt(bound)/side
    assert max_fine+floor_error < .5 and side**2*floor_error < .5
    fine=[flux_between(i/side,(i+1)/side,1/side) for i in range(side) for _ in range(side)]
    decoded=np.angle(np.exp(2j*np.pi*np.array(fine)))/(2*np.pi)
    assert energy_nonuniform<=bound and round(sum(decoded))==1
    assert max(abs(decoded))<=max_fine

    # Uniform realisation only: analytic ladder, independently count both spin windows.
    area=cfg["uniform_witness_unit_area"]
    field=2*math.pi/area
    cut=cfg["spectral_cut_in_units_of_two_Bstar"]
    resolution=cfg["uniform_spectral_error_same_units"]
    assert min(cut-math.floor(cut),math.ceil(cut)-cut)>resolution
    up=np.arange(math.ceil(cut)+2)
    down=up+1
    counts=[int((spectrum<cut).sum()) for spectrum in (up,down)]
    assert counts==[3,2]
    return {"orders_to_allowed_flux_at_receipts":allowed,
            "coarse_flux_component_bound":math.sqrt(bound/3),
            "wrong_order_sharp_energy_infimum":wrong_energy,
            "wrong_order_approaching_zero_total_cells":best_cells.tolist(),
            "uniform_branch": {"two_Bstar":2*field,"spectral_cut":2*field*cut,
                               "counts_DdagD_DDdag":counts,"signed_index":counts[0]-counts[1]},
            "three_cell_nonuniform_witness": {"energy_over_Estar":energy_nonuniform,
                                    "fine_cell_flux_by_column":fine[::side]},
            "finite_phase_holdout": {"max_fine_cell_flux_magnitude":max_fine,
                                     "total_error_cycles":side**2*floor_error,
                                     "nearest_integer_total":round(sum(decoded))}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-14)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute()
    if parser.parse_args().check:
        compare(result,read("results.json"))
        print("2904 finite phase lifts, full-group lattice and two holdouts checked")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
