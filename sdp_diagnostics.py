"""
High-accuracy SDP diagnostics for the 20 leading eight-vertex graphs (Table IV).

For each graph the Lovasz theta SDP
    max Tr(J X)  s.t.  X >= 0, Tr X = 1, X_ij = 0 on edges
is solved with CLARABEL in the same formulation as dual_certificate.py, and the
following quantities are reported:
    r_p          = |Tr X - 1|                      (affine trace residual)
    r_edge       = max_{(i,j) in E} |X_ij|         (affine edge residual)
    lambda_min_X = smallest eigenvalue of X        (primal PSD feasibility)
    r_d          = y - Tr(J X)                     (signed primal-dual objective difference)
    lambda_min_S = smallest eigenvalue of the dual slack S = y I - J + sum_e z_e B_e
Graphs are listed in the manuscript order of Tables I and IV (11-edge graph in
row 4, 12-edge graph in row 5); see README for the correspondence with
data/top50_certification.csv. Writes data/sdp_diagnostics_top20.csv.
"""
import csv, os
import numpy as np
import cvxpy as cp
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'sdp_diagnostics_top20.csv')

# Manuscript order (Tables I and IV)
TOP20 = ['GCQb`o', 'GCR`r_', 'GCrb`o', 'GCQbdo', 'GCRb`w', 'GCp`dO', 'GQyurg',
         'GCpdag', 'GQyurw', 'GUZurw', 'GCpbdO', 'GCRbdo', 'GCp`eO', 'GCp`eg',
         'GCp`eo', 'GCp`fW', 'GCp`fo', 'GCp`fw', 'GCp`f{', 'GCp`fO']


def diagnostics(edges, n=8):
    J = np.ones((n, n))
    X = cp.Variable((n, n), symmetric=True)
    B_list = []
    for i, j in edges:
        B = np.zeros((n, n)); B[i, j] = B[j, i] = 0.5
        B_list.append(B)
    tr = cp.trace(X) == 1
    ec = [cp.trace(B @ X) == 0 for B in B_list]
    prob = cp.Problem(cp.Maximize(cp.trace(J @ X)), [X >> 0, tr] + ec)
    prob.solve(solver='CLARABEL', verbose=False)
    Xv = (X.value + X.value.T) / 2
    primal = float(np.trace(J @ Xv))
    y_raw = float(tr.dual_value)
    z_raw = np.array([float(c.dual_value) for c in ec])
    best = None
    for sign in (+1, -1):          # dual sign convention, as in dual_certificate.py
        y, z = sign * y_raw, sign * z_raw
        S = y * np.eye(n) - J + sum(ze * B for ze, B in zip(z, B_list))
        cand = (abs(y - primal), y - primal, float(np.linalg.eigvalsh((S + S.T) / 2)[0]))
        if best is None or cand[0] < best[0]:
            best = cand
    return {'theta_clarabel': primal,
            'r_p': abs(float(np.trace(Xv)) - 1),
            'r_edge': max(abs(float(Xv[i, j])) for i, j in edges),
            'lambda_min_X': float(np.linalg.eigvalsh(Xv)[0]),
            'r_d': best[1], 'lambda_min_S': best[2], 'status': prob.status}


if __name__ == '__main__':
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = []
    for rank, g6 in enumerate(TOP20, 1):
        G = nx.from_graph6_bytes(g6.encode())
        d = diagnostics(sorted(G.edges()))
        rows.append({'rank': rank, 'graph6': g6, 'edges': G.number_of_edges(), **d})
        print(f"{rank:>2} {g6:<8} {d['theta_clarabel']:.5f} {d['r_p']:.1e} {d['r_edge']:.1e} "
              f"{d['lambda_min_X']:.1e} {d['r_d']:+.1e} {d['lambda_min_S']:+.1e} {d['status']}")
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', OUT)
