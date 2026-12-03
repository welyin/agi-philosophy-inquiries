"""Reuse of the same finite Wilson-loop state: source work and two-copy noise."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def check():
    nface, width = 24, 128
    j = np.arange(width)
    profile = np.sqrt(2/(width+1))*np.sin(np.pi*(j+1)/(width+1))
    v1, v2 = (float(profile[k:] @ profile[:-k]) for k in (1, 2))
    theta = 2*math.pi/nface
    # The root angle is minus the sum of 23 independently prepared angles.
    m1 = np.exp(1j*theta) * v1**(nface-1)
    m2 = np.exp(2j*theta) * v2**(nface-1)
    phase = math.pi/2-theta
    mean = (1+(np.exp(1j*phase)*m1).real)/2
    cov_t = (1+(np.exp(2j*phase)*m2).real)/8 - (mean-0.5)**2
    assert abs(mean-.5)<1e-14
    assert abs(cov_t-(1-v2**23)/8)<1e-14
    # Independently form the root law on eighth-k harmonics with a discrete convolution.
    grid = 12288
    source = np.fft.ifft(profile, grid)*grid
    prob = abs(np.roll(source,grid//nface))**2/grid
    transformed = np.fft.fft(prob)**(nface-1)
    root = np.fft.ifft(transformed).real[(-np.arange(grid))%grid]
    tr = (1+np.cos(phase+2*np.pi*np.arange(grid)/grid))/2
    assert abs(root @ tr - mean)<1e-12 and abs(root @ tr**2 - mean**2 - cov_t)<1e-12
    # Actual finite bank costs: after each occupied arm one source flux increments.
    runs = 64
    receipts = {}
    for label, left, right in (("one_from_left",1.,0.),("equilibrium_quarter",.25,.25),
                                ("biased_mode",.85,.15)):
        w=(left+right)/2
        dist=np.array([1.])
        for _ in range(runs):
            dist=np.convolve(dist,[1-w,w])
        k=np.arange(len(dist))
        value=float(dist @ (4*k**2))
        assert abs(value-4*(runs*w*(1-w)+(runs*w)**2))<1e-9
        receipts[label]={"occupation_of_winding_arm":w, "same_source_work_kappa":round(value,9),
                         "fresh_sources_work_kappa":4*runs*w,
                         "same_source_covariance_net_counts":round((left-right)**2*cov_t,14)}
    # For equal energy packets E-mu_R=2 units, multiply count covariance by 4.
    max_delta=8*(width-1+runs)+4
    bank=4000000
    return {"cosine_moments":{"v1":round(v1,13),"v2":round(v2,13)},
            "root_quadrature_bright":round(mean,13),
            "root_two_arrival_covariance":round(cov_t,14),
            "root_both_bright_same":round(mean**2+cov_t,14),
            "root_both_bright_fresh":round(mean**2,14),
            "biased_two_energy_packet_heat_covariance":round(4*(.85-.15)**2*cov_t,14),
            "work_on_nonroot_face_away_from_root":receipts,
            "bank_width":bank, "uniform_conditional_success_floor_all_64_packets":round((1-2*max_delta/bank)**runs,12),
            "scope":"Independent modes in a paid synchronized source, no heat or magnetic flux measured in a human experiment."}


blob = (json.dumps(check(),ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode()
out=HERE/"independent_results.json"
if "--check" in sys.argv:
    old=json.loads(out.read_text(encoding="utf-8"))
    assert old==json.loads(blob), (old,json.loads(blob))
else:
    out.write_bytes(blob)
print("PASS",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
