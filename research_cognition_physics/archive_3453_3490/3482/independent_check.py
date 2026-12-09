"""Band-limited incident work packet, propagated by the two-site transfer matrix."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def channel_vectors(kinetic):
    assert np.all(kinetic > 0) and np.all(kinetic < 4)
    k = np.arccos(1-kinetic/2)
    return np.exp(1j*k), 2*np.sin(k)


def scatter(k_in_energy, j, levels, interior):
    total = k_in_energy + levels[j]/2
    left, vl = channel_vectors(total-levels/2)
    right, vr = channel_vectors(total-levels)
    unit = np.eye(2)
    zero = np.zeros((2,2))
    advance = np.block([[(2-total)*unit+interior, -unit], [unit, zero]])
    # Leads x=-1,-2,... and x=2,3,... . Both mid sites x=0,1 are explicit.
    incident = np.vstack((unit,np.diag(left.conj())))[:,j]
    reflected = np.vstack((unit,np.diag(left)))
    outgoing = np.vstack((unit,np.diag(right.conj())))
    advance = advance @ advance
    unknown = np.linalg.solve(np.column_stack((advance @ reflected, -outgoing)),
                              -advance @ incident)
    rr, tt = vl*abs(unknown[:2])**2/vl[j], vr*abs(unknown[2:])**2/vl[j]
    assert abs(np.sum(rr+tt)-1) < 2.e-13
    work = rr @ (levels[j]/2-levels/2) + tt @ (levels[j]/2-levels)
    material = rr @ (levels/2) + tt @ levels - levels[j]/2
    assert abs(work+material)<2.e-13
    return np.r_[rr, tt, work]


def integrate(levels, interior, count, width):
    z, weight = np.polynomial.legendre.leggauss(count)
    # A pure incoming packet with this probability density in kinetic energy.
    weight = weight*(1+np.cos(math.pi*z))/2
    assert abs(sum(weight)-1)<2.e-14
    return np.array([sum(w*scatter(2+.5*width*u,j,levels,interior)
                         for w,u in zip(weight,z)) for j in range(2)])


def run():
    electric = np.diag([0.,1.2])
    exchange = .2*np.array([[1.,math.sqrt(8)],[math.sqrt(8),-1.]])
    levels, v = np.linalg.eigh(electric+exchange)
    width = .1
    windows = []
    for j in (0,1):
        for m in (0,1):
            center = 2+levels[j]/2-levels[m]
            kinetic = np.array([center-width/2,center+width/2])
            windows.append({"incident":j, "transmitted":m,
                            "outgoing_kinetic_band":kinetic.tolist(),
                            "positive_outgoing_k_band":np.arccos(1-kinetic/2).tolist()})
    ordered = sorted(w["outgoing_kinetic_band"] for w in windows)
    gap = min(ordered[i+1][0]-ordered[i][1] for i in range(3))
    assert abs(gap-(np.ptp(levels)/2-width)) < 2.e-14
    rows = []
    for label, middle in (("electric",electric+exchange/2),("exchange",exchange+electric/2)):
        mid = v.T @ middle @ v
        a = integrate(levels,mid,36,width)
        b = integrate(levels,mid,72,width)
        discrepancy = float(np.max(abs(a-b)))
        assert discrepancy < 1.e-13
        tt = b[:,2:4]
        trans = float(np.sum(tt)/2)
        diag = np.trace(tt)
        anti = np.sum(tt)-diag
        rows.append({"first_rate_updated":label,"reflection_by_input_and_final":b[:,:2].tolist(),
                     "transmission_by_input_and_final":tt.tolist(),
                     "cursor_kinetic_change_all_events_by_input":b[:,4].tolist(),
                     "Bell_right_success":trans,
                     "normalized_Bell_overlap_any_ideal_common_time":float(diag/(4*trans)),
                     "normalized_Bell_overlap_best_unitary":float(max(diag,anti)/(4*trans)),
                     "outbound_conditional_choi_negativity":0.,
                     "quadrature_repeat_max_difference":discrepancy})
    return {"units":"hbar=1, hop=1, two intermediate sites",
            "incident_kinetic_support":[2-width/2,2+width/2],
            "matter_energies":levels.tolist(), "four_outgoing_windows":windows,
            "strict_gap_between_adjacent_outgoing_windows":gap, "routes":rows}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,rel_tol=2.e-10,abs_tol=3.e-13)
    return a==b


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    file=Path(__file__).with_name("independent_results.json")
    result=run()
    if cli.parse_args().check:
        assert same(result,json.loads(file.read_text(encoding="utf-8")))
        print("3482 independent check passed")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
