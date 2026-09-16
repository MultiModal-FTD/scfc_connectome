#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from common import load_config


def fixed_mask(ref: np.ndarray, q: float) -> np.ndarray:
    n = ref.shape[0]
    ii, jj = np.triu_indices(n, 1)
    w = np.asarray(ref[ii, jj], float)
    m = max(1, int(round(float(q) * len(w))))
    order = np.argsort(w)[::-1]
    keep = order[:m]
    M = np.zeros((n, n), bool)
    M[ii[keep], jj[keep]] = True
    M |= M.T
    return M


def connected_components(B: np.ndarray, active: np.ndarray) -> list[int]:
    active = np.asarray(active, bool)
    seen = np.zeros(len(active), bool)
    sizes: list[int] = []
    for st in np.where(active)[0]:
        if seen[st]:
            continue
        stack = [int(st)]
        seen[st] = True
        size = 0
        while stack:
            u = stack.pop()
            size += 1
            nbrs = np.where(B[u] & active & (~seen))[0]
            if len(nbrs):
                seen[nbrs] = True
                stack.extend(int(x) for x in nbrs)
        sizes.append(size)
    return sizes


def normalized_lambda2(W: np.ndarray, active: np.ndarray) -> float:
    idx = np.where(active)[0]
    if len(idx) < 2:
        return 0.0
    X = np.asarray(W[np.ix_(idx, idx)], float).copy()
    np.fill_diagonal(X, 0.0)
    d = X.sum(axis=1)
    good = d > 0
    # Any isolated active node means the active graph is disconnected.
    if not np.all(good):
        return 0.0
    inv = 1.0 / np.sqrt(d)
    L = np.eye(len(idx)) - (inv[:, None] * X * inv[None, :])
    vals = np.linalg.eigvalsh((L + L.T) / 2.0)
    vals = np.sort(np.real(vals))
    if len(vals) < 2:
        return 0.0
    val = float(max(vals[1], 0.0))
    return 0.0 if val < 1e-12 else val


def binary_global_efficiency(B: np.ndarray) -> float:
    n = B.shape[0]
    if n < 2:
        return 0.0
    D = shortest_path(B.astype(np.uint8), directed=False, unweighted=True)
    ok = np.isfinite(D) & (D > 0)
    inv = np.zeros_like(D, dtype=float)
    inv[ok] = 1.0 / D[ok]
    return float(inv.sum() / (n * (n - 1)))


def coreness(B: np.ndarray, active: np.ndarray | None = None) -> np.ndarray:
    n = B.shape[0]
    if active is None:
        active = np.ones(n, bool)
    active = np.asarray(active, bool).copy()
    core = np.zeros(n, int)
    if active.sum() == 0:
        return core
    deg = (B & active[:, None] & active[None, :]).sum(axis=1).astype(int)
    remaining = active.copy()
    k = 0
    while remaining.any():
        changed = True
        while changed:
            changed = False
            rm = np.where(remaining & (deg <= k))[0]
            if len(rm):
                changed = True
                for u in rm:
                    remaining[u] = False
                    core[u] = k
                    nbrs = np.where(B[u] & remaining)[0]
                    deg[nbrs] -= 1
        if remaining.any():
            k += 1
    return core


def graph_metrics(W: np.ndarray, active: np.ndarray, n_original: int) -> dict[str, float]:
    X = np.asarray(W, float).copy()
    X[~np.isfinite(X)] = 0.0
    X[X < 0] = 0.0
    np.fill_diagonal(X, 0.0)
    X[~active, :] = 0.0
    X[:, ~active] = 0.0
    B = X > 0
    comps = connected_components(B, active)
    n_active = int(active.sum())
    giant = max(comps) if comps else 0
    c = coreness(B, active)
    return {
        'n_remaining_nodes': n_active,
        'n_present_edges': int(np.count_nonzero(np.triu(B, 1))),
        'giant_component_fraction': giant / max(n_original, 1),
        'giant_fraction_of_remaining': giant / max(n_active, 1),
        'n_components_active': len(comps),
        'lambda2_norm': normalized_lambda2(X, active),
        'global_efficiency_binary': binary_global_efficiency(B),
        'max_coreness': int(c.max()) if n_active else 0,
        'mean_coreness_active': float(c[active].mean()) if n_active else 0.0,
    }


def q_grid(unit: str) -> np.ndarray:
    hi = 0.80 if unit == 'node' else 0.90
    return np.round(np.arange(0.0, hi + 0.0001, 0.05), 6)


def attack_curve(
    W0: np.ndarray,
    order: np.ndarray,
    unit: str,
    qvals: np.ndarray,
    candidate_edges: tuple[np.ndarray, np.ndarray] | None = None,
) -> pd.DataFrame:
    n = W0.shape[0]
    rows = []
    base = None
    for q in qvals:
        W = np.asarray(W0, float).copy()
        active = np.ones(n, bool)
        k = int(round(float(q) * len(order)))
        k = min(max(k, 0), len(order))
        if unit == 'node':
            if k:
                active[np.asarray(order[:k], int)] = False
        elif unit == 'edge':
            if candidate_edges is None:
                raise ValueError('candidate_edges required for edge attack')
            ei, ej = candidate_edges
            if k:
                z = np.asarray(order[:k], int)
                W[ei[z], ej[z]] = 0.0
                W[ej[z], ei[z]] = 0.0
        else:
            raise ValueError(unit)
        m = graph_metrics(W, active, n)
        if base is None:
            base = m.copy()
        m['q'] = float(q)
        m['removed_count'] = k
        m['lambda2_relative'] = m['lambda2_norm'] / base['lambda2_norm'] if base['lambda2_norm'] > 0 else np.nan
        m['efficiency_relative'] = m['global_efficiency_binary'] / base['global_efficiency_binary'] if base['global_efficiency_binary'] > 0 else np.nan
        m['max_coreness_relative'] = m['max_coreness'] / base['max_coreness'] if base['max_coreness'] > 0 else np.nan
        rows.append(m)
    return pd.DataFrame(rows)


def auc(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.trapz(np.asarray(y, float), np.asarray(x, float)))


def first_q_below(q: np.ndarray, y: np.ndarray, threshold: float) -> float:
    y = np.asarray(y, float)
    ok = np.isfinite(y) & (y <= threshold)
    return float(q[np.argmax(ok)]) if ok.any() else np.nan


def curve_summary(df: pd.DataFrame) -> dict[str, float]:
    q = df['q'].to_numpy(float)
    gcc = df['giant_component_fraction'].to_numpy(float)
    relgcc = df['giant_fraction_of_remaining'].to_numpy(float)
    eff = df['efficiency_relative'].to_numpy(float)
    lam = df['lambda2_relative'].to_numpy(float)
    core = df['max_coreness_relative'].to_numpy(float)
    drops = np.diff(gcc)
    qmaxdrop = float(q[1:][np.argmin(drops)]) if len(drops) else np.nan
    return {
        'auc_giant': auc(q, gcc),
        'auc_giant_relative': auc(q, relgcc),
        'auc_efficiency_relative': auc(q, np.nan_to_num(eff, nan=0.0)),
        'auc_lambda2_relative': auc(q, np.nan_to_num(lam, nan=0.0)),
        'q_maxdrop_giant': qmaxdrop,
        'q_fragment_remaining90': first_q_below(q, relgcc, 0.90),
        'q_fragment_remaining50': first_q_below(q, relgcc, 0.50),
        'q_lambda2_10pct': first_q_below(q, lam, 0.10),
        'q_efficiency_50pct': first_q_below(q, eff, 0.50),
        'q_coreness_50pct': first_q_below(q, core, 0.50),
    }


def descending_order(primary: np.ndarray, secondary: np.ndarray | None = None) -> np.ndarray:
    p = np.asarray(primary, float)
    p = np.nan_to_num(p, nan=-np.inf)
    if secondary is None:
        return np.argsort(p)[::-1]
    s = np.asarray(secondary, float)
    s = np.nan_to_num(s, nan=-np.inf)
    return np.lexsort((-s, -p))


def loso_decline_orders(
    raw: np.ndarray,
    ref: np.ndarray,
    mask: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """LOSO empirical node/edge decline rankings, identical across visits per subject."""
    S, T, n, _ = raw.shape
    if T < 3:
        raise ValueError('Need 3 visits for empirical longitudinal attack ordering')
    ii, jj = np.where(np.triu(mask, 1))
    ref_edge = ref[ii, jj]
    eps_e = np.maximum(np.abs(ref_edge) * 0.01, 1e-12)
    ref_strength = np.where(mask, ref, 0.0).sum(axis=1)
    eps_n = np.maximum(np.abs(ref_strength) * 0.01, 1e-12)

    edge_change = np.full((S, 2, len(ii)), np.nan)
    node_change = np.full((S, 2, n), np.nan)
    for si in range(S):
        for k, (t0, t1) in enumerate(((0, 1), (1, 2))):
            a0 = np.where(mask, raw[si, t0], 0.0)
            a1 = np.where(mask, raw[si, t1], 0.0)
            w0, w1 = a0[ii, jj], a1[ii, jj]
            edge_change[si, k] = np.log((w1 + eps_e) / (w0 + eps_e))
            s0, s1 = a0.sum(axis=1), a1.sum(axis=1)
            node_change[si, k] = np.log((s1 + eps_n) / (s0 + eps_n))

    node_orders: list[np.ndarray] = []
    edge_orders: list[np.ndarray] = []
    for si in range(S):
        keep = np.ones(S, bool)
        keep[si] = False
        node_score = -np.nanmedian(node_change[keep].reshape(-1, n), axis=0)
        edge_score = -np.nanmedian(edge_change[keep].reshape(-1, len(ii)), axis=0)
        node_orders.append(descending_order(node_score, ref_strength))
        edge_orders.append(descending_order(edge_score, ref_edge))
    return node_orders, edge_orders, ref_strength, ref_edge, (ii, jj)


def reference_coreness_order(mask: np.ndarray, ref_strength: np.ndarray) -> np.ndarray:
    c = coreness(mask.astype(bool))
    return descending_order(c.astype(float), ref_strength)


def random_null(
    W_by_visit: np.ndarray,
    unit: str,
    qvals: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
    candidate_edges: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random attack null using GCC only; same random order across visits within a permutation."""
    T, n, _ = W_by_visit.shape
    qs = np.asarray(qvals, float)
    curves = np.empty((n_perm, T, len(qs)), float)
    aucs = np.empty((n_perm, T), float)
    n_items = n if unit == 'node' else len(candidate_edges[0])  # type: ignore[index]

    for p in range(n_perm):
        order = rng.permutation(n_items)
        for ti in range(T):
            W0 = np.asarray(W_by_visit[ti], float)
            vals = []
            for q in qs:
                W = W0.copy()
                active = np.ones(n, bool)
                k = min(int(round(float(q) * n_items)), n_items)
                if unit == 'node':
                    if k:
                        active[order[:k]] = False
                else:
                    ei, ej = candidate_edges  # type: ignore[misc]
                    if k:
                        z = order[:k]
                        W[ei[z], ej[z]] = 0.0
                        W[ej[z], ei[z]] = 0.0
                B = W > 0
                comps = connected_components(B, active)
                giant = max(comps) if comps else 0
                vals.append(giant / n)
            curves[p, ti] = vals
            aucs[p, ti] = auc(qs, curves[p, ti])

    curve_rows = []
    auc_rows = []
    for ti in range(T):
        x = curves[:, ti, :]
        for qi, q in enumerate(qs):
            v = x[:, qi]
            curve_rows.append({
                'visit_index': ti,
                'q': float(q),
                'giant_mean': float(v.mean()),
                'giant_sd': float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                'giant_q025': float(np.quantile(v, 0.025)),
                'giant_q975': float(np.quantile(v, 0.975)),
            })
        v = aucs[:, ti]
        auc_rows.append({
            'visit_index': ti,
            'null_auc_mean': float(v.mean()),
            'null_auc_sd': float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            'null_auc_q025': float(np.quantile(v, 0.025)),
            'null_auc_q975': float(np.quantile(v, 0.975)),
        })
    return pd.DataFrame(curve_rows), pd.DataFrame(auc_rows)


def parse_exclusions(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    d = pd.read_csv(path)
    if 'subject' not in d.columns:
        raise ValueError('Exclusion CSV must contain subject')
    if 'exclude' in d.columns:
        d = d[d['exclude'].astype(bool)]
    return set(d['subject'].astype(str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--densities', default='0.10,0.20,0.30')
    ap.add_argument('--primary-density', type=float, default=0.20)
    ap.add_argument('--random-permutations', type=int, default=100)
    ap.add_argument('--seed', type=int, default=20260916)
    ap.add_argument('--exclude-csv', type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg['out_root'])
    src = root / '09_structural_longitudinal'
    out = root / '12_percolation' / 'attacks'
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(src / 'structural_complete3.npz', allow_pickle=False)
    refd = np.load(src / 'structural_reference_baseline.npz', allow_pickle=False)
    raw = np.asarray(d['structural_raw'], float)
    subjects = d['subjects'].astype(str)
    visits = d['visits'].astype(str)
    ref = np.asarray(refd['reference_raw'], float)
    n = ref.shape[0]

    excluded = parse_exclusions(args.exclude_csv)
    if excluded:
        keep = np.array([s not in excluded for s in subjects], bool)
        raw, subjects = raw[keep], subjects[keep]

    if raw.ndim != 4 or raw.shape[1] != 3 or raw.shape[2:] != (n, n):
        raise ValueError(f'Unexpected complete3 shape: {raw.shape}')
    if len(subjects) < 3:
        raise ValueError('Need at least 3 complete-3-wave subjects')

    densities = [float(x) for x in args.densities.split(',') if x.strip()]
    if not any(abs(x - args.primary_density) < 1e-9 for x in densities):
        raise ValueError('primary density must be in --densities')

    curve_parts = []
    summary_rows = []
    order_rows = []
    random_curve_parts = []
    random_auc_parts = []

    for density in densities:
        mask = fixed_mask(ref, density)
        node_emp, edge_emp, ref_strength, ref_edge, edges = loso_decline_orders(raw, ref, mask)
        ei, ej = edges
        node_strength_order = descending_order(ref_strength)
        node_core_order = reference_coreness_order(mask, ref_strength)
        edge_strength_order = descending_order(ref_edge)

        # Save cohort-level reference ranks, plus subject-specific LOSO empirical ranks.
        for rank, node in enumerate(node_strength_order, start=1):
            order_rows.append({'density': density, 'subject': '__REFERENCE__', 'unit': 'node', 'attack': 'reference_strength', 'rank': rank, 'item': int(node), 'score': float(ref_strength[node])})
        cref = coreness(mask.astype(bool))
        for rank, node in enumerate(node_core_order, start=1):
            order_rows.append({'density': density, 'subject': '__REFERENCE__', 'unit': 'node', 'attack': 'reference_coreness', 'rank': rank, 'item': int(node), 'score': float(cref[node])})
        for rank, eidx in enumerate(edge_strength_order, start=1):
            order_rows.append({'density': density, 'subject': '__REFERENCE__', 'unit': 'edge', 'attack': 'reference_strength', 'rank': rank, 'item': int(eidx), 'edge_i': int(ei[eidx]), 'edge_j': int(ej[eidx]), 'score': float(ref_edge[eidx])})

        for si, subject in enumerate(subjects):
            Wvis = np.where(mask[None, :, :], raw[si], 0.0)
            attacks = [
                ('node', 'empirical_decline_LOSO', node_emp[si]),
                ('node', 'reference_strength', node_strength_order),
                ('node', 'reference_coreness', node_core_order),
                ('edge', 'empirical_decline_LOSO', edge_emp[si]),
                ('edge', 'reference_strength', edge_strength_order),
            ]
            for rank, node in enumerate(node_emp[si], start=1):
                order_rows.append({'density': density, 'subject': subject, 'unit': 'node', 'attack': 'empirical_decline_LOSO', 'rank': rank, 'item': int(node)})
            for rank, eidx in enumerate(edge_emp[si], start=1):
                order_rows.append({'density': density, 'subject': subject, 'unit': 'edge', 'attack': 'empirical_decline_LOSO', 'rank': rank, 'item': int(eidx), 'edge_i': int(ei[eidx]), 'edge_j': int(ej[eidx])})

            for unit, attack, order in attacks:
                qvals = q_grid(unit)
                for ti, visit in enumerate(visits):
                    cdf = attack_curve(Wvis[ti], order, unit, qvals, edges if unit == 'edge' else None)
                    cdf.insert(0, 'attack', attack)
                    cdf.insert(0, 'unit', unit)
                    cdf.insert(0, 'density', density)
                    cdf.insert(0, 'visit', visit)
                    cdf.insert(0, 'subject', subject)
                    curve_parts.append(cdf)
                    s = curve_summary(cdf)
                    s.update({'subject': subject, 'visit': visit, 'density': density, 'unit': unit, 'attack': attack})
                    summary_rows.append(s)

            # Exploratory random null only at the primary backbone density.
            if abs(density - args.primary_density) < 1e-9 and args.random_permutations > 0:
                seed = args.seed + si * 100003
                rng = np.random.default_rng(seed)
                for unit in ('node', 'edge'):
                    qvals = q_grid(unit)
                    rc, ra = random_null(
                        Wvis,
                        unit=unit,
                        qvals=qvals,
                        n_perm=args.random_permutations,
                        rng=rng,
                        candidate_edges=edges if unit == 'edge' else None,
                    )
                    rc.insert(0, 'unit', unit)
                    rc.insert(0, 'density', density)
                    rc.insert(0, 'subject', subject)
                    rc['visit'] = rc['visit_index'].map({i: v for i, v in enumerate(visits)})
                    random_curve_parts.append(rc.drop(columns=['visit_index']))
                    ra.insert(0, 'unit', unit)
                    ra.insert(0, 'density', density)
                    ra.insert(0, 'subject', subject)
                    ra['visit'] = ra['visit_index'].map({i: v for i, v in enumerate(visits)})
                    random_auc_parts.append(ra.drop(columns=['visit_index']))

    curves = pd.concat(curve_parts, ignore_index=True)
    summaries = pd.DataFrame(summary_rows)
    orders = pd.DataFrame(order_rows)

    curves.to_csv(out / 'percolation_curves.csv.gz', index=False, compression='gzip')
    summaries.to_csv(out / 'percolation_subject_summary.csv', index=False)
    orders.to_csv(out / 'percolation_attack_orders.csv.gz', index=False, compression='gzip')

    group = (
        summaries.groupby(['density', 'unit', 'attack', 'visit'], dropna=False)
        .agg(
            n=('subject', 'nunique'),
            auc_giant_mean=('auc_giant', 'mean'),
            auc_giant_median=('auc_giant', 'median'),
            q_maxdrop_median=('q_maxdrop_giant', 'median'),
            q_fragment90_median=('q_fragment_remaining90', 'median'),
            q_lambda2_10pct_median=('q_lambda2_10pct', 'median'),
            q_efficiency_50pct_median=('q_efficiency_50pct', 'median'),
        )
        .reset_index()
    )
    group.to_csv(out / 'percolation_group_summary.csv', index=False)

    # Longitudinal changes in robustness summaries.
    delta_rows = []
    metrics = [
        'auc_giant', 'auc_giant_relative', 'auc_efficiency_relative',
        'auc_lambda2_relative', 'q_maxdrop_giant', 'q_fragment_remaining90',
        'q_lambda2_10pct', 'q_efficiency_50pct', 'q_coreness_50pct'
    ]
    for keys, g in summaries.groupby(['subject', 'density', 'unit', 'attack']):
        z = g.set_index('visit')
        for v0, v1 in ((str(visits[0]), str(visits[1])), (str(visits[1]), str(visits[2])), (str(visits[0]), str(visits[2]))):
            if v0 not in z.index or v1 not in z.index:
                continue
            row = {'subject': keys[0], 'density': keys[1], 'unit': keys[2], 'attack': keys[3], 'interval': f'{v0}_to_{v1}'}
            for m in metrics:
                row[f'delta_{m}'] = float(z.loc[v1, m] - z.loc[v0, m]) if np.isfinite(z.loc[v1, m]) and np.isfinite(z.loc[v0, m]) else np.nan
            delta_rows.append(row)
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(out / 'percolation_longitudinal_deltas.csv', index=False)

    if random_curve_parts:
        random_curves = pd.concat(random_curve_parts, ignore_index=True)
        random_aucs = pd.concat(random_auc_parts, ignore_index=True)
        random_curves.to_csv(out / 'percolation_random_null_curves.csv.gz', index=False, compression='gzip')
        random_aucs.to_csv(out / 'percolation_random_null_auc.csv', index=False)

        # Compare deterministic AUC against the matched random-attack null.
        comp = summaries.merge(random_aucs, on=['subject', 'visit', 'density', 'unit'], how='left')
        comp['auc_vs_random_z'] = (comp['auc_giant'] - comp['null_auc_mean']) / comp['null_auc_sd'].replace(0, np.nan)
        comp.to_csv(out / 'percolation_vs_random.csv', index=False)

    metadata = {
        'cohort': 'complete3 structural only',
        'n_subjects': int(len(subjects)),
        'subjects_excluded': sorted(excluded),
        'visits': visits.tolist(),
        'densities': densities,
        'primary_density_for_random_null': args.primary_density,
        'random_permutations': int(args.random_permutations),
        'seed': int(args.seed),
        'weight_source': 'structural_raw / cfg primary_layer',
        'backbone': 'fixed baseline reference top-density mask',
        'empirical_attack_order': 'leave-one-subject-out median longitudinal log-ratio decline pooled across M000→M016 and M016→M032; same order applied to all visits of that subject',
        'node_q_max': 0.80,
        'edge_q_max': 0.90,
        'q_step': 0.05,
        'interpretation': 'Exploratory until visual QC exclusions are finalized. Negative longitudinal delta AUC indicates lower robustness at the later visit.',
    }
    (out / 'percolation_run_metadata.json').write_text(json.dumps(metadata, indent=2))

    print('============================================================')
    print('PERCOLATION COMPLETE')
    print('============================================================')
    print(f'N complete-3-wave subjects: {len(subjects)}')
    print(f'Densities: {densities}')
    print(f'Random null permutations @ density {args.primary_density:.2f}: {args.random_permutations}')
    print(f'Output: {out}')
    print()
    print(group.to_string(index=False))


if __name__ == '__main__':
    main()
