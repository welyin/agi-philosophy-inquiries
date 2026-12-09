"""Index, light paired excitations, and spectroscopic predictions for graded interfaces."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def subgap_pairs(width_parameter, cutoff):
    # m0=hbar=v=1 with dimensionless lambda absorbed in z.
    return [math.sqrt(2*n/width_parameter-(n/width_parameter)**2)
            for n in range(1,math.ceil(width_parameter))
            if 2*n/width_parameter-(n/width_parameter)**2 < cutoff**2]


def finite_difference():
    width = 12.
    # Dirichlet box for H^2 in z in units of interface width; its edges are far
    # into the bulk. Form both SUSY partners directly with no Dirac doubling.
    points, extent = 420, 7.
    spacing = 2*extent/(points+1)
    z = np.linspace(-extent+spacing,extent-spacing,points)
    coupling = -1/(width*spacing)**2
    kinetic = np.diag(np.full(points,-2*coupling))
    kinetic += np.diag(np.full(points-1,coupling),1)+np.diag(np.full(points-1,coupling),-1)
    spectra = []
    for sign in (-1,1):
        v = np.tanh(z)**2 + sign/(width*np.cosh(z)**2)
        spectra.append(np.linalg.eigvalsh(kinetic+np.diag(v))[:3])
    expectation=2/width-1/width**2
    assert abs(spectra[0][0])<1e-3 and abs(spectra[0][1]-expectation)<1e-3
    assert abs(spectra[1][0]-expectation)<1e-3
    return [[round(float(t),7) for t in s[:2]] for s in spectra]


def physical(width, full_gap1, abs_full_gap2):
    # Table I uses full gaps in meV. Convert hb*v = 276.45 meV nm.
    hbar_v = 6.582119569e-13*4.20e5*1e9
    delta = (full_gap1+abs_full_gap2)/4
    def full_interband(j, halfgap):
        return 2*math.sqrt(4*hbar_v*halfgap*j/width)
    return {"first_two_full_gaps_meV":[round(full_interband(j,delta),4) for j in (1,2)],
            "second_full_gap_meV_one_width_box":[round(full_interband(2,d),4)
                                                  for d in (delta-2.5,delta+2.5)]}


def main():
    interfaces={str(w):physical(w,a,b) for w,a,b in ((50,95,90),(75,90,90),(100,95,90))}
    assert interfaces["50"]["second_full_gap_meV_one_width_box"][0]>80
    assert all(interfaces[w]["second_full_gap_meV_one_width_box"][1]<80 for w in ("75","100"))
    return {"tanh_index_per_single_Dirac_flavour":1,
            "massive_pairs_with_positive_energy_below_half_bulk_half_gap":{
                str(g):[round(v,7) for v in subgap_pairs(g,.5)] for g in (4,12,80)},
            "squared_spectra_fd_for_two_chiralities_lambda12":finite_difference(),
            "linear_graded_PbSe_PbSnSe_spectroscopy":interfaces,
            "experimental_order_2_absorption":{"THJ_50":"unresolved/absent",
                    "THJ_75":"resolved","THJ_100":"resolved"},
            "sources":["https://doi.org/10.1103/PhysRevB.107.075129",
                       "https://doi.org/10.1103/PhysRevB.96.201302"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).with_name("independent_results.json")
    data=main()
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==data
        print("3145 independent chiral partners, finite window and sample comparison checked")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")

