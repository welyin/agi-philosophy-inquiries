"""Recover a finite inventory's payment coincidences from an unlabelled memory difference."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path


def rank(rows):
    work = [list(map(Fraction, row)) for row in rows]
    r = 0
    for j in range(len(work[0])):
        pivot = next((i for i in range(r,len(work)) if work[i][j]), None)
        if pivot is None:
            continue
        work[r], work[pivot] = work[pivot], work[r]
        scale = work[r][j]
        work[r] = [x/scale for x in work[r]]
        for k in range(r+1,len(work)):
            factor = work[k][j]
            work[k] = [x-factor*y for x,y in zip(work[k],work[r])]
        r += 1
    return r


def readings(table):
    return ([sum(row) for row in table],
            [sum(row[j] for row in table) for j in range(3)],
            [sum(table[i][j] for i in range(3) for j in range(3) if i-j==d)
             for d in range(-2,3)])


def compute():
    prev = Path(__file__).resolve().parents[1]/"2421"/"results.json"
    inputs = json.loads(prev.read_text(encoding="utf-8"))
    table = inputs["N_by_sign_k1_k2"]
    xy = [(x,y) for x in range(3) for y in range(3)]
    rows = [[x==k for x,y in xy] for k in range(3)]
    rows += [[y==k for x,y in xy] for k in range(3)]
    rows += [[x-y==k for x,y in xy] for k in range(-2,3)]
    kernel = [[-1,1,0],[1,0,-1],[0,-1,1]]
    kflat = sum(kernel,[])
    assert rank(rows) == 8
    assert all(sum(a*b for a,b in zip(row,kflat))==0 for row in rows)
    assert rank(rows + [[(x,y)==(2,2) for x,y in xy]]) == 9
    out = {}
    for sign in ("1","-1"):
        arr = table[sign]
        p,q,dist = readings(arr)
        odd = dist[1]+dist[3]
        reconstructed = Fraction(p[1]+q[1]-odd,2)
        assert reconstructed == arr[1][1]
        assert arr[2][2] == 0
        radius = min(arr[x][y] for x,y in xy if kernel[x][y] < 0)
        alt = [[arr[x][y]+radius*kernel[x][y] for y in range(3)] for x in range(3)]
        assert min(sum(alt,[]))>=0 and readings(arr)==readings(alt)
        if sign == "1":
            assert radius>0 and arr[0][0]>0
        out[sign] = {"count_all_starts":inputs["denominator_all_six"],
                     "marginals_at_one":[p[1],q[1]],"odd_memory":odd,
                     "both_one_recovered":int(reconstructed),"zero_memory":dist[2],
                     "true_double_given_zero_and_sign":str(reconstructed/dist[2]),
                     "allowed_added_double_two_without_energy_cap":radius}
    return {"round":2425,"exact_ranks":[8,9],"difference_kernel":kernel,"observed":out}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).with_name("independent_results.json")
    payload=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or path.exists():
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2425 independent",hashlib.sha256(payload).hexdigest()[:12])


if __name__=="__main__":
    main()
