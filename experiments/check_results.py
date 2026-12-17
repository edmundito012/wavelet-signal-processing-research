"""Compare regenerated CSV evidence with the checked baseline.

Wall-clock times are intentionally ignored. Numerical tolerances accommodate
minor platform differences; labels, event counts and all other fields are checked.
"""
import argparse
import csv
import math
from pathlib import Path

def check(dataset):
    root=Path(__file__).resolve().parents[1]
    for group in (f'ecg-{dataset}',f'applications-{dataset}'):
        for reference in sorted((root/'results/verified'/group).glob('*.csv')):
            generated=root/'results/generated'/group/reference.name
            with reference.open() as a,generated.open() as b:
                expected=list(csv.DictReader(a)); actual=list(csv.DictReader(b))
            if len(expected)!=len(actual):
                raise AssertionError(f'Row count mismatch: {generated}')
            for x,y in zip(expected,actual):
                if x.keys()!=y.keys():
                    raise AssertionError(f'Column mismatch: {generated}')
                for key in x:
                    if key=='cpu_time_s':
                        continue
                    try:
                        a,b=float(x[key]),float(y[key])
                    except ValueError:
                        assert x[key]==y[key],(generated,key,x[key],y[key])
                    else:
                        assert math.isclose(a,b,abs_tol=1e-4,rel_tol=1e-4),(generated,key,a,b)
            print(f'PASS: {group}/{reference.name}')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=['synthetic','scipy'],default='synthetic')
    check(parser.parse_args().dataset)
