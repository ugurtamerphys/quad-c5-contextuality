"""
Integer-relation search of Sec. IV E for eta_3(Quad-C5).

Reads the best numerical value from data/eta3_certification.csv (500 SLSQP
starts, written by certification.py) and runs PSLQ (mpmath) on (1, x, x^2) with
a tolerance matched to the optimizer accuracy. The returned relation
-4 - 2x + x^2 = 0 has the positive root 1 + sqrt(5); the script also prints the
distance between the numerical value and 1 + sqrt(5). This only suggests the
closed form; eta_3 = 1 + sqrt(5) is proved in Proposition IV.2.
"""
import csv, os
from mpmath import mp, mpf, pslq, sqrt

HERE = os.path.dirname(os.path.abspath(__file__))
vals = {r['quantity']: r['value'] for r in csv.DictReader(open(os.path.join(HERE, 'data', 'eta3_certification.csv')))}
mp.dps = 30
x = mpf(vals['best_numerical_eta3'])
rel = pslq([1, x, x**2], tol=mpf('1e-11'), maxcoeff=100, maxsteps=10**5)
print('eta_3 (numerical)       =', vals['best_numerical_eta3'])
print('PSLQ relation (1,x,x^2) =', rel)
print('|eta_3 - (1+sqrt5)|     =', mp.nstr(abs(x - (1 + sqrt(5))), 3))
