# Quad-C5: Maximum Contextuality Gap on Eight Vertices

Code and data accompanying the paper

> **The Quad-C5 Graph: Maximum Contextuality Gap on Eight Vertices**  
> U. Tamer, B. Ünal, A. Dizdar, Z. Gedik, Ö. E. Müstecaplıoğlu  
> [arXiv:2605.12828](https://arxiv.org/abs/2605.12828)

Release v1.1.0 accompanies the revised manuscript. It adds the fixed-dimension
optimization behind Table V, an independent verification script, the
four-dimensional Quad-C5 realization, the SDP diagnostics of Table IV and the
reference searches for n = 5 and n = 7. The data files now live in `data/`,
which is where `certification.py` writes them.

## Repository contents

### Scripts

| File | Description |
|------|-------------|
| `certification.py` | Exhaustive search over all 11,117 connected 8-vertex graphs: independence number, Lovász theta with SCS and CLARABEL, residuals, numerical ranges of the leading graphs, and a 500-start SLSQP run for η₃(Quad-C5). Writes the four CSV files of v1.0.0 into `data/`. |
| `sdp_diagnostics.py` | High-accuracy CLARABEL diagnostics of the 20 leading graphs (r_p, r_edge, λ_min(X), r_d, λ_min(S)). |
| `reference_n5_n7.py` | Reference searches over all 21 connected 5-vertex and 853 connected 7-vertex graphs. |
| `dimension_search.py` | Three-stage fixed-dimension search of Sec. III D for the six leading graphs, d = 3 and d = 4, 300 seeded starts each. |
| `verify_results.py` | Independent check of the output of `dimension_search.py`; reads only the CSV files. Also writes the Gram matrix and optimal state of the four-dimensional Quad-C5 realization. |
| `integer_relation_eta3.py` | PSLQ integer-relation search on the numerical η₃(Quad-C5) of `data/eta3_certification.csv` (Sec. IV E). |
| `noise_robustness.py` | Critical visibility under state depolarization. |
| `dual_certificate.py` | Dual SDP certificate for ϑ(Quad-C5). |

### Data

| File | Description |
|------|-------------|
| `graph8.g6` | McKay database of all non-isomorphic simple graphs on 8 vertices (https://users.cecs.anu.edu.au/~bdm/data/) |
| `data/all_n8_results.csv` | α and ϑ for all 11,117 connected 8-vertex graphs |
| `data/top50_certification.csv` | SCS and CLARABEL values and residuals for the top 50 graphs |
| `data/certified_intervals.csv` | Numerical ranges of ϑ for the top 3 graphs from repeated runs (not rigorous intervals) |
| `data/eta3_certification.csv` | η₃(Quad-C5) from 500 SLSQP starts |
| `data/sdp_diagnostics_top20.csv` | SDP diagnostics of the 20 leading graphs |
| `data/reference_n5_n7.csv` | Best graphs for n = 5 and n = 7 |
| `data/graph_identifiers.csv` | Catalogue and manuscript graph6 codes, CSV rows and edge lists of the six leading graphs |
| `results/summary.csv` | η₃ and η₄ of the six leading graphs |
| `results/restarts_<graph>_d<d>.csv` | λ_max and largest edge overlap for every start |
| `results/vectors_<graph>_d<d>.csv` | Best accepted configuration, vertex labels as in Table VI |
| `results/vectors_rank1_quadc5_d4.csv` | Four-dimensional Quad-C5 realization, vertex order of Eq. (35) |
| `results/state_rank1_quadc5_d4.csv` | Its optimal state (eigenvector of the largest eigenvalue of Σᵢ vᵢvᵢᵀ) |
| `results/gram_rank1_quadc5_d4.csv` | Its Gram matrix |

## Graph identifiers

The six leading graphs, with their position in `data/all_n8_results.csv`. Ranks 4 and 5
have the same ϑ to within 1e-8, below the solver resolution, so their order in the CSV
files is opposite to the paper. Use the graph6 code, not the row number, to match them.

| Paper | Edges | graph6 (catalogue) | Row in CSV |
|---|---|---|---|
| Rank 1 (Quad-C5) | 10 | `` GCQb`o `` | 1 |
| Rank 2 | 11 | `` GCR`r_ `` | 2 |
| Rank 3 (Wagner) | 12 | `` GCrb`o `` | 3 |
| Rank 4 | 11 | `GCQbdo` | 5 |
| Rank 5 | 12 | `` GCRb`w `` | 4 |
| Rank 6 | 10 | `` GCp`dO `` | 6 |

graph6 codes depend on the vertex labelling. With the labels of Table VI, ranks 1, 2, 4,
5 and 6 have the catalogue codes above. The cyclic Wagner graph of Table VI has the code
`GhdHKc`, and the map from its labels 0–7 to the catalogue labels is (0,3,6,1,4,7,2,5).

## Which script produces which table

| Paper | Script |
|---|---|
| Sec. IV A (n = 5 and n = 7 references) | `reference_n5_n7.py` |
| Table I (top 10 by Δ) | `certification.py` |
| Table II (critical visibility) | `noise_robustness.py` |
| Table III (numerical ranges) | `certification.py` |
| Table IV (SDP diagnostics) | `sdp_diagnostics.py`; the Quad-C5 row also by `dual_certificate.py` |
| Sec. IV E (integer relation for η₃) | `integer_relation_eta3.py` |
| Table V (dimension classification and diagnostics) | `dimension_search.py`, checked by `verify_results.py` |
| Table VI (edge lists) | edge lists in `dimension_search.py`; identifiers in `data/graph_identifiers.csv` |
| Appendix A, four-dimensional realization | `results/vectors_rank1_quadc5_d4.csv` and the files above |

## Requirements

```
pip install numpy scipy networkx cvxpy clarabel scs matplotlib tqdm mpmath
```

Tested with Python 3.12.2, NumPy 2.1.3, SciPy 1.17.1, NetworkX 3.6.1, CVXPY 1.8.2,
CLARABEL 0.11.1 and SCS 3.2.11.

## Usage

```
python reference_n5_n7.py     # about 10 s
python sdp_diagnostics.py     # about 10 s
python dimension_search.py    # writes results/; about 2 h on 8 cores
python verify_results.py      # prints ALL CHECKS PASSED
python integer_relation_eta3.py
python noise_robustness.py
python dual_certificate.py
python certification.py       # full 11,117-graph search; long
```

`dimension_search.py` assigns start k of each (graph, d) job the seed
`numpy.random.default_rng([2026, d, k])`, so the output does not depend on the number of
processes. Two complete runs on the machine above gave identical files. Bitwise identity
across platforms or library versions is not guaranteed; the reported values and
classifications should be.

## Notes on what the numerics establish

* The fixed-dimension search is non-convex. A value above α found by `dimension_search.py`
  is a constructive proof of a violation in that dimension; failure to find one is not a
  proof that none exists. For Quad-C5, η₃ = 1 + √5 is proved in the paper.
* A start is accepted only if its largest edge overlap max |⟨vᵢ|vⱼ⟩| after the final stage
  is below 1e-12. Accepted solutions lie between 1e-15 and 1e-13.
* That η₄ equals ϑ for the six graphs holds at the precision shown, not exactly.
* The SDP values are high-precision numerical results, not exact certificates.

## License

CC BY 4.0, see `LICENSE`. `graph8.g6` is redistributed from B. D. McKay's graph database.
