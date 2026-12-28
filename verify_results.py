"""
Independent check of the output of dimension_search.py. Uses only the CSV files.

For every best-vector file: unit norms (|norm - 1| < 1e-12), orthogonality on every edge, lambda_max
recomputed from the vectors, agreement with summary.csv, and eta_d <= theta.
Identifies each graph by graph6 code against data/all_n8_results.csv, and writes
the Gram matrix of the four-dimensional Quad-C5 realization.
"""
import csv, os, sys
import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
ALL = os.path.join(HERE, 'data', 'all_n8_results.csv')
sys.path.insert(0, HERE)
from dimension_search import GRAPHS

catalogue = list(csv.DictReader(open(ALL)))
summary = {(r['graph'], int(r['d'])): r for r in csv.DictReader(open(os.path.join(RES, 'summary.csv')))}

failures = 0
def check(cond, msg):
    global failures
    if not cond:
        failures += 1
        print('  FAIL:', msg)

print(f"{'graph':<14}{'graph6':<10}{'csv rank':<9}{'d':<3}{'lambda_max':<16}{'theta':<12}{'max|<vi|vj>|':<14}{'max|norm-1|'}")
for name, edges in GRAPHS.items():
    G = nx.Graph(edges)
    match = [r for r in catalogue if nx.is_isomorphic(G, nx.from_graph6_bytes(r['graph6'].encode()))]
    check(len(match) == 1, f'{name}: {len(match)} catalogue matches')
    g6, rank, theta = match[0]['graph6'], match[0]['rank'], float(match[0]['theta_scs'])
    for d in (3, 4):
        path = os.path.join(RES, f'vectors_{name}_d{d}.csv')
        if not os.path.exists(path):
            check(False, f'{name} d={d}: no vectors file (no accepted start)')
            continue
        rows = list(csv.reader(open(path)))[1:]
        V = np.array([[float(x) for x in r[1:]] for r in rows])
        check(V.shape == (8, d), f'{name} d={d}: shape {V.shape}')
        lam = float(np.linalg.eigvalsh(V.T @ V)[-1])
        orth = max(abs(float(V[a] @ V[b])) for a, b in edges)
        norm = float(np.max(np.abs(np.linalg.norm(V, axis=1) - 1)))
        s = summary[(name, d)]
        check(abs(lam - float(s['lambda_max'])) < 1e-9, f'{name} d={d}: lambda {lam} vs summary {s["lambda_max"]}')
        check(lam <= theta + 1e-6, f'{name} d={d}: lambda {lam} above theta {theta}')
        check(orth < 1e-12, f'{name} d={d}: orthogonality error {orth:.1e}')
        check(norm < 1e-12, f'{name} d={d}: normalization error {norm:.1e}')
        check((lam > 3 + 1e-6) == (s['contextual'] == 'yes'), f'{name} d={d}: contextual flag')
        print(f'{name:<14}{g6:<10}{rank:<9}{d:<3}{lam:<16.10f}{theta:<12.8f}{orth:<14.1e}{norm:.1e}')

V = np.array([[float(x) for x in r[1:]] for r in list(csv.reader(open(os.path.join(RES, 'vectors_rank1_quadc5_d4.csv'))))[1:]])
lam = float(np.linalg.eigvalsh(V.T @ V)[-1])
check(abs(lam - 3.46784373) < 1e-8, f'Quad-C5 d=4: {lam} vs 3.46784373')
gram = V @ V.T
with open(os.path.join(RES, 'gram_rank1_quadc5_d4.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['vertex'] + list(range(8)))
    for i in range(8):
        w.writerow([i] + [f'{x:.15f}' for x in gram[i]])
ev, evec = np.linalg.eigh(V.T @ V)
psi = evec[:, -1] * np.sign(evec[np.argmax(np.abs(evec[:, -1])), -1])
with open(os.path.join(RES, 'state_rank1_quadc5_d4.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['component', 'psi'])
    for j in range(4):
        w.writerow([j + 1, f'{psi[j]:.15f}'])
score = float(sum((V[i] @ psi) ** 2 for i in range(8)))
check(abs(score - lam) < 1e-9, f'optimal state score {score} vs {lam}')
gram_lam = float(np.linalg.eigvalsh(gram)[-1])  # V V^T and sum_i P_i = V^T V share their nonzero spectrum
check(abs(gram_lam - lam) < 1e-9, f'Gram check: {gram_lam} vs {lam}')
print(f'\nQuad-C5 d=4: lambda_max = {lam:.10f}, Gram rank = {np.linalg.matrix_rank(gram, 1e-9)}')
print('ALL CHECKS PASSED' if failures == 0 else f'{failures} CHECK(S) FAILED')
sys.exit(1 if failures else 0)
