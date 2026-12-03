"""Source positions of the actual creditor and debtor matter to a finite tidal probe."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def response(radius, aperture):
    # Four freely falling ends; independently evaluate vector accelerations for unit G and total mass.
    axes = np.eye(2)
    effect = []
    for source_axis in axes:
        centres = np.asarray([radius*source_axis, -radius*source_axis])
        signed = []
        for axis in axes:
            ends = []
            for detector in (aperture*axis, -aperture*axis):
                rel = centres-detector
                accel = np.sum(rel / (np.linalg.norm(rel, axis=1)[:, None]**3), axis=0)/2
                ends.append(float(accel @ axis))
            signed.append((ends[0]-ends[1])/(2*aperture))
        effect.append(signed[0]-signed[1])
    direct = effect[0]-effect[1]
    analytic = 2*(2*radius/(radius**2-aperture**2)**2 + (radius**2+aperture**2)**(-1.5))
    assert abs(direct-analytic) <= 1e-12*abs(analytic)
    return direct


def evaluate():
    # Dimensionless: divide all radii by the receiver radius a. Express output in G Q/(c² a³).
    close, load, far = 0.75, 1., 1.5
    b1, b2 = 0.1, 0.4
    def coefficient(radius):
        return response(radius, b1)
    pay_near = (coefficient(load)-coefficient(far))/(coefficient(close)-coefficient(far))
    assert 0 < pay_near < 1
    def closed_read(b, weight):
        return response(load,b) - weight*response(close,b) - (1-weight)*response(far,b)
    assert abs(closed_read(b1, pay_near)) < 1.e-12
    holdout = closed_read(b2,pay_near)
    sensitivity_b1 = abs(response(close,b1)-response(far,b1))
    sensitivity_b2 = abs(response(close,b2)-response(far,b2))
    allowed_error = 0.002
    noisy_holdout = sorted(closed_read(b2,pay_near+d) for d in (-allowed_error,allowed_error))
    assert noisy_holdout[1] < -1
    return dict(geometry_unit='a = receiver radius; signal unit G times mean signed Q / (c² a³)',
                payment_radii=[close,far], detector_half_spans=[b1,b2],
                independent_probability_to_park_debited_material_near=round(pay_near,12),
                first_double_difference=0, second_double_difference=round(holdout,12),
                second_with_colocated_debits=0, payment_probability_tolerance=allowed_error,
                first_bound_at_tolerance=round(allowed_error*sensitivity_b1,12),
                second_interval_at_tolerance=[round(x,12) for x in noisy_holdout],
                response_derivative_per_routing_probability_at_second=round(sensitivity_b2,12))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    raw=json.dumps(evaluate(),indent=2)+'\n'
    out=HERE/'independent_results.json'
    if parser.parse_args().check:
        assert out.read_text(encoding='utf8')==raw
    else:
        out.write_text(raw,encoding='utf8')
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
