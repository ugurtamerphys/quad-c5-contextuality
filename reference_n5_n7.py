"""
Reference searches of Sec. IV A: all connected non-isomorphic graphs on n = 5
and n = 7 vertices (21 and 853 graphs), taken from the NetworkX graph atlas.
For each graph alpha is computed by exhaustive search and theta by the SDP of
Eq. (3) with CLARABEL; the graph with the largest gap Delta = theta - alpha is
reported and compared with C5 and C7. Writes data/reference_n5_n7.csv.
"""
import csv, os
from itertools import combinations
import numpy as np
import cvxpy as cp
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'data', 'reference_n5_n7.csv')


def alpha(G):
    nodes = list(G)
    for k in range(len(nodes), 0, -1):
        for S in combinations(nodes, k):
            if not any(G.has_edge(u, v) for u, v in combinations(S, 2)):
                return k
    return 0


def theta(G):
    n = G.number_of_nodes(); idx = {v: i for i, v in enumerate(G)}
    X = cp.Variable((n, n), PSD=True)
    cons = [cp.trace(X) == 1] + [X[idx[u], idx[v]] == 0 for u, v in G.edges()]
    return float(cp.Problem(cp.Maximize(cp.sum(X)), cons).solve(solver='CLARABEL'))


if __name__ == '__main__':
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = []
    for n, ref in ((5, nx.cycle_graph(5)), (7, nx.cycle_graph(7))):
        graphs = [G for G in nx.graph_atlas_g() if G.number_of_nodes() == n and nx.is_connected(G)]
        res = sorted(((theta(G) - alpha(G), G) for G in graphs), key=lambda t: -t[0])
        best_gap, best = res[0]
        rows.append({'n': n, 'connected_graphs': len(graphs),
                     'best_graph6': nx.to_graph6_bytes(best, header=False).decode().strip(),
                     'best_is_cycle': nx.is_isomorphic(best, ref),
                     'alpha': alpha(best), 'theta': f'{theta(best):.8f}', 'delta': f'{best_gap:.8f}',
                     'second_delta': f'{res[1][0]:.8f}'})
        print(rows[-1])
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
