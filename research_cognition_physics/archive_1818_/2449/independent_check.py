"""Three unlabeled mirror images, an orbital torque and a fourth image."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARDINAL = ((1, 0), (0, 1), (-1, 0), (0, -1))


def sample(orientation, z):
    rays = []
    for x, y in CARDINAL:
        vx, vy = -orientation * y, orientation * x
        rays.append((Q(x) + z * vx, Q(y) + z * vy, vx, vy))
    return rays


def coordinates(group):
    return sorted((x, y) for x, y, _, _ in group)


def fourth_imaginary(group):
    return sum(4*x*y*(x*x-y*y) for x,y,_,_ in group)/len(group)


def compute():
    rows = []
    for z in (Q(-1), Q(0), Q(1)):
        first, second = sample(1, z), sample(-1, z)
        assert coordinates(first) == coordinates(second)
        assert sorted(r[2:] for r in first) == sorted(r[2:] for r in second)
        for sign, path in ((1, first),(-1, second)):
            assert all(x*vy-y*vx == sign for x,y,vx,vy in path)
        rows.append(dict(z_over_L=float(z), positions_in_R=[
            [int(x),int(y)] for x,y in coordinates(first)]))
    plus, minus = (sample(o, Q(1,2)) for o in (1,-1))
    assert fourth_imaginary(plus) == Q(3,2)
    assert fourth_imaginary(minus) == Q(-3,2)
    assert coordinates(plus) != coordinates(minus)
    return dict(round=2449, length_R_over_L=0.5,
                n_z_abs=round(2/math.sqrt(5),12),
                abs_Lz_c_over_total_energy_R=round(1/math.sqrt(5),12),
                three_unlabeled_images=rows,
                extra_plane_z_over_L=0.5,
                slit_fourth_imag_in_R4=[float(fourth_imaginary(g)) for g in (plus,minus)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    done = parser.parse_args().check
    data = compute()
    path = HERE/"independent_results.json"
    if done or path.exists():
        assert json.loads(path.read_bytes()) == data
    else:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    print("2449 independent",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
