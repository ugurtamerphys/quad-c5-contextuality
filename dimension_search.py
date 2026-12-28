"""
Fixed-dimension search for the six leading eight-vertex graphs (Table V).

eta_d(G) = max over unit vectors v_0..v_7 in R^d with <v_i|v_j> = 0 on every edge
of lambda_max(sum_i |v_i><v_i|).

Three-stage search of Sec. III D, 300 random starts per graph and dimension:
  1. L-BFGS-B on the orthogonality loss L_perp
  2. L-BFGS-B on -w_lam*lambda_max + w_perp*L_perp + w_norm*(norm penalty)
  3. SLSQP with norm and orthogonality as equality constraints
w_perp = 5.0e4, w_lam = 0.3, w_norm = 5.0e3.

A start is accepted only if its largest edge overlap |<v_i|v_j>| after stage 3 is
below 1e-12; eta_d is the largest lambda_max among accepted starts. Converged
solutions sit at 1e-14 to 1e-13, so the cut leaves a factor of ten of headroom while
excluding starts that buy a larger lambda_max with a slightly violated edge.

Start k of a (graph, d) job uses default_rng([SEED, d, k]), so every run gives the
same numbers regardless of how the jobs are distributed over processes.

Writes results/summary.csv, results/restarts_<graph>_d<d>.csv and
results/vectors_<graph>_d<d>.csv (best vectors, vertex labels as in Table VI).
"""
import csv, os, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize

N = 8
N_RESTARTS = 300
SEED = 2026
W_ORTH, W_NORM, W_EIG = 5.0e4, 5.0e3, 0.3
PHASE1_TOL = 1e-3
FEAS_TOL = 1e-12
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

# Edge lists as in Table VI of the paper (Quad-C5 labelling of Eq. (35)).
GRAPHS = {
    'rank1_quadc5': [(0,3),(0,5),(1,4),(1,6),(2,5),(2,6),(2,7),(3,6),(3,7),(4,7)],
    'rank2':        [(0,3),(0,5),(1,4),(1,5),(1,7),(2,5),(2,6),(2,7),(3,6),(3,7),(4,6)],
    'rank3_wagner': [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,0),(0,4),(1,5),(2,6),(3,7)],
    'rank4':        [(0,3),(0,5),(0,7),(1,4),(1,6),(2,5),(2,6),(2,7),(3,6),(3,7),(4,7)],
    'rank5':        [(0,3),(0,5),(1,4),(1,5),(1,6),(2,5),(2,6),(2,7),(3,6),(3,7),(4,7),(5,7)],
    'rank6':        [(0,3),(0,4),(0,7),(1,4),(1,5),(2,5),(2,6),(2,7),(3,6),(4,7)],
}
ALPHA = 3


def _norm(V):
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-15)


def orth_error(V, edges):
    return max(abs(float(V[a] @ V[b])) for a, b in edges)


def lam_max(V):
    return float(np.linalg.eigvalsh(V.T @ V)[-1])


def phase1(p0, d, edges):
    def fg(p):
        V = _norm(p.reshape(N, d))
        loss, g = 0.0, np.zeros((N, d))
        for u, v in edges:
            ip = float(V[u] @ V[v])
            loss += ip * ip
            gu, gv = 2*ip*V[v], 2*ip*V[u]
            g[u] += gu - (gu @ V[u])*V[u]
            g[v] += gv - (gv @ V[v])*V[v]
        return loss, g.ravel()
    return minimize(fg, p0, jac=True, method='L-BFGS-B',
                    options={'ftol': 1e-30, 'gtol': 1e-20, 'maxiter': 5000}).x


def phase2(p0, d, edges):
    def fg(p):
        raw = p.reshape(N, d)
        sn = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-15)
        V = raw / sn
        ev, evec = np.linalg.eigh(V.T @ V)
        lam, u = ev[-1], evec[:, -1]
        dL = 2 * (V @ u).reshape(-1, 1) * u.reshape(1, -1)
        g = np.zeros_like(raw)
        for i in range(N):
            gi = dL[i]
            g[i] -= W_EIG*(gi - (gi @ V[i])*V[i])/sn[i, 0]
        orth = 0.0
        for a, b in edges:
            ip = float(V[a] @ V[b])
            orth += ip * ip
            ga, gb = 2*ip*V[b], 2*ip*V[a]
            g[a] += W_ORTH*(ga - (ga @ V[a])*V[a])/sn[a, 0]
            g[b] += W_ORTH*(gb - (gb @ V[b])*V[b])/sn[b, 0]
        nd = sn.ravel() - 1
        for i in range(N):
            g[i] += W_NORM*2*nd[i]*raw[i]/sn[i, 0]
        return -W_EIG*lam + W_ORTH*orth + W_NORM*float(nd @ nd), g.ravel()
    return minimize(fg, p0, jac=True, method='L-BFGS-B',
                    options={'ftol': 1e-30, 'gtol': 1e-20, 'maxiter': 30000}).x


def phase3(V0, d, edges):
    def obj(p):
        return -lam_max(_norm(p.reshape(N, d)))
    nc = [{'type': 'eq', 'fun': lambda p, i=i: float(p.reshape(N, d)[i] @ p.reshape(N, d)[i]) - 1}
          for i in range(N)]
    oc = [{'type': 'eq', 'fun': lambda p, a=a, b=b: float(_norm(p.reshape(N, d))[a] @ _norm(p.reshape(N, d))[b])}
          for a, b in edges]
    res = minimize(obj, V0.ravel(), method='SLSQP', constraints=nc + oc,
                   options={'ftol': 1e-12, 'maxiter': 5000})
    return _norm(res.x.reshape(N, d)), bool(res.success)


def run_start(task):
    name, d, k = task
    edges = GRAPHS[name]
    rng = np.random.default_rng([SEED, d, k])
    V1 = _norm(phase1(rng.standard_normal(N*d)*0.5, d, edges).reshape(N, d))
    if orth_error(V1, edges) > PHASE1_TOL:
        return (k, 0, '', '', ''), None
    V2 = _norm(phase2(V1.ravel(), d, edges).reshape(N, d))
    V3, ok = phase3(V2, d, edges)
    lam, err = lam_max(V3), orth_error(V3, edges)
    return (k, 1, int(ok), f'{lam:.12f}', f'{err:.3e}'), V3


def write_job(name, d, results):
    edges = GRAPHS[name]
    rows, best = [], (-np.inf, None, np.inf)
    for row, V in results:
        rows.append(row)
        if V is not None and float(row[4]) < FEAS_TOL and float(row[3]) > best[0]:
            best = (float(row[3]), V, float(row[4]))
    n_restarts = len(rows)
    tag = f'{name}_d{d}'
    with open(os.path.join(OUT, f'restarts_{tag}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['start', 'phase1_passed', 'slsqp_success', 'lambda_max', 'max_orth_error'])
        w.writerows(rows)
    lam, V, err = best
    passed = [r for r in rows if r[1]]
    lams = np.array([float(r[3]) for r in passed if float(r[4]) < FEAS_TOL])
    if V is None:  # no start passed the feasibility cut (possible with few starts)
        print(f'warning: {tag}: no accepted start; no vectors file written')
        return {'graph': name, 'd': d, 'edges': len(edges), 'alpha': ALPHA,
                'lambda_max': '', 'max_orth_error': '', 'contextual': 'no accepted start',
                'starts': n_restarts, 'phase1_passed': len(passed), 'feasible': 0,
                'within_1e-6_of_best': 0}
    with open(os.path.join(OUT, f'vectors_{tag}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['vertex'] + [f'x{j+1}' for j in range(d)])
        for i in range(N):
            w.writerow([i] + [f'{x:.15f}' for x in V[i]])
    return {'graph': name, 'd': d, 'edges': len(edges), 'alpha': ALPHA,
            'lambda_max': f'{lam:.10f}', 'max_orth_error': f'{err:.3e}',
            'contextual': 'yes' if lam > ALPHA + 1e-6 else 'no',
            'starts': n_restarts, 'phase1_passed': len(passed),
            'feasible': len(lams),
            'within_1e-6_of_best': int(np.sum(lams > lam - 1e-6))}


if __name__ == '__main__':
    n_restarts = int(sys.argv[1]) if len(sys.argv) > 1 else N_RESTARTS
    os.makedirs(OUT, exist_ok=True)
    jobs = [(g, d) for g in GRAPHS for d in (3, 4)]
    tasks = [(g, d, k) for g, d in jobs for k in range(n_restarts)]
    t0 = time.time()
    with Pool(os.cpu_count()) as pool:
        out = pool.map(run_start, tasks, chunksize=1)
    by_job = {job: [] for job in jobs}
    for (g, d, _), res in zip(tasks, out):
        by_job[(g, d)].append(res)
    summary = [write_job(g, d, by_job[(g, d)]) for g, d in jobs]
    print(f'{len(tasks)} starts in {time.time() - t0:.0f} s')
    with open(os.path.join(OUT, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)
