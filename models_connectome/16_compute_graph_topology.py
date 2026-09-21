#!/usr/bin/env python3

from pathlib import Path
import argparse, re, warnings
import numpy as np
import pandas as pd
import networkx as nx

warnings.filterwarnings("ignore")

BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")
FROZEN = BASE / "derivatives/stats/cohort_tables/00_FROZEN_multimodal_longitudinal_cohort.csv"
OUT = BASE / "derivatives/connectomes/15_spatiotemporal_phenotype/connectome_metrics"
OUT.mkdir(parents=True, exist_ok=True)

DENSITIES = [0.10, 0.20, 0.30]
VISITS = ["M000", "M016", "M032"]

def canon(x):
    if pd.isna(x): return np.nan
    return re.sub(r"[^A-Z0-9]", "", re.sub(r"^SUB[-_]?", "", str(x).strip().upper()))

def load_matrix(path):
    p = Path(path)

    if p.suffix.lower() == ".npy":
        a = np.load(p)

    elif p.suffix.lower() == ".npz":
        z = np.load(p)
        if "sift2" not in z.files:
            raise ValueError("NPZ does not contain required structural matrix key: sift2")
        a = z["sift2"]

    else:
        for sep in [",", "\t", r"\s+"]:
            try:
                a = pd.read_csv(p, sep=sep, header=None, engine="python").to_numpy(float)
                if a.shape == (116,116): break
            except: a = None
        if a is None or a.shape != (116,116):
            try:
                a = pd.read_csv(p, index_col=0).to_numpy(float)
            except: pass

    a = np.asarray(a, float)
    if a.shape != (116,116): raise ValueError(f"Expected 116x116, got {a.shape}")

    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    a = (a + a.T) / 2
    np.fill_diagonal(a, 0)
    return a

def threshold_fixed_density(W, density):
    n = W.shape[0]
    iu = np.triu_indices(n, 1)
    w = W[iu]
    possible = len(w)
    m = int(round(density * possible))

    positive = np.where(w > 0)[0]
    if len(positive) < m: m = len(positive)

    keep = positive[np.argsort(w[positive])[::-1][:m]]
    A = np.zeros((n,n), dtype=np.uint8)

    i, j = iu[0][keep], iu[1][keep]
    A[i,j] = A[j,i] = 1
    return A

def lcc_graph(G):
    if G.number_of_nodes() == 0: return G.copy()
    if nx.is_connected(G): return G
    nodes = max(nx.connected_components(G), key=len)
    return G.subgraph(nodes).copy()

def graph_metrics(G):
    n = G.number_of_nodes()
    e = G.number_of_edges()
    components = nx.number_connected_components(G)
    LCC = lcc_graph(G)

    clustering = nx.average_clustering(G)
    efficiency = nx.global_efficiency(G)
    path_length = nx.average_shortest_path_length(LCC) if LCC.number_of_nodes() > 1 else np.nan

    return {
        "n_nodes": n,
        "n_edges": e,
        "density_actual": nx.density(G),
        "connected": nx.is_connected(G),
        "n_components": components,
        "lcc_n": LCC.number_of_nodes(),
        "clustering": clustering,
        "global_efficiency": efficiency,
        "char_path_length": path_length
    }

def randomize_degree_preserving(G, seed):
    R = G.copy()
    e = R.number_of_edges()

    if e < 2: return R

    try:
        nx.double_edge_swap(
            R,
            nswap=max(10*e, 1),
            max_tries=max(100*e, 1000),
            seed=seed
        )
    except:
        pass

    return R

def rich_club_raw(G):
    try:
        return nx.rich_club_coefficient(G, normalized=False, Q=100, seed=0)
    except TypeError:
        return nx.rich_club_coefficient(G, normalized=False)

def compute_one(W, density, n_null, seed):
    A = threshold_fixed_density(W, density)
    G = nx.from_numpy_array(A)

    gm = graph_metrics(G)
    phi = rich_club_raw(G)

    random_metrics = []
    random_phi = {}

    for r in range(n_null):
        R = randomize_degree_preserving(G, seed + r)
        rm = graph_metrics(R)
        random_metrics.append(rm)

        rp = rich_club_raw(R)
        for k,v in rp.items():
            random_phi.setdefault(k, []).append(v)

    rand = pd.DataFrame(random_metrics)

    C_rand = rand["clustering"].mean()
    L_rand = rand["char_path_length"].mean()

    gm["clustering_random_mean"] = C_rand
    gm["char_path_random_mean"] = L_rand
    gm["global_efficiency_random_mean"] = rand["global_efficiency"].mean()

    gm["small_world_sigma"] = (
        (gm["clustering"] / C_rand) /
        (gm["char_path_length"] / L_rand)
        if C_rand > 0 and L_rand > 0 and gm["char_path_length"] > 0
        else np.nan
    )

    rc_rows = []

    for k,v in phi.items():
        vals = np.asarray(random_phi.get(k, []), float)
        vals = vals[np.isfinite(vals)]
        rmean = vals.mean() if len(vals) else np.nan

        rc_rows.append({
            "k": k,
            "phi": v,
            "phi_random_mean": rmean,
            "phi_norm": v/rmean if np.isfinite(rmean) and rmean > 0 else np.nan
        })

    rc = pd.DataFrame(rc_rows)

    valid = rc["phi_norm"].replace([np.inf,-np.inf],np.nan).dropna()
    gm["rich_club_phi_norm_mean"] = valid.mean() if len(valid) else np.nan
    gm["rich_club_phi_norm_max"] = valid.max() if len(valid) else np.nan
    gm["rich_club_k_valid"] = len(valid)

    return gm, rc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="CSV with subject_key, visit, path")
    ap.add_argument("--pattern", default="", help="Optional substring used to select one matrix family")
    ap.add_argument("--nulls", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260918)
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest)
    manifest["subject_key"] = manifest["subject_key"].map(canon)
    manifest["visit"] = manifest["visit"].astype(str).str.upper()

    frozen = pd.read_csv(FROZEN)
    frozen["subject_key"] = frozen["subject_key"].map(canon)
    if "include_primary" in frozen.columns:
        frozen = frozen[frozen["include_primary"].fillna(True)]

    keep = set(frozen["subject_key"])
    group = frozen.drop_duplicates("subject_key").set_index("subject_key")["group"].to_dict()

    manifest = manifest[
        manifest["subject_key"].isin(keep) &
        manifest["visit"].isin(VISITS)
    ].copy()

    if args.pattern:
        manifest = manifest[manifest["path"].astype(str).str.contains(args.pattern, case=False, regex=False)]

    dup = manifest.duplicated(["subject_key","visit"], keep=False)
    if dup.any():
        print(manifest.loc[dup, ["subject_key","visit","path"]].to_string(index=False))
        raise RuntimeError("More than one matrix remains per subject/visit. Use --pattern to select one family.")

    print(f"Manifest rows: {len(manifest)}")
    print(f"Subjects: {manifest.subject_key.nunique()}")
    print(manifest["visit"].value_counts().sort_index())

    global_rows = []
    rc_rows = []
    failures = []

    for idx,row in manifest.reset_index(drop=True).iterrows():
        sid, visit, path = row["subject_key"], row["visit"], row["path"]

        try:
            W = load_matrix(path)

            for density in DENSITIES:
                gm, rc = compute_one(
                    W,
                    density=density,
                    n_null=args.nulls,
                    seed=args.seed + idx*1000 + int(density*100)
                )

                gm.update({
                    "subject_key": sid,
                    "group": group.get(sid),
                    "visit": visit,
                    "density": density,
                    "is_primary_density": density == 0.20,
                    "source_path": path
                })

                global_rows.append(gm)

                rc["subject_key"] = sid
                rc["group"] = group.get(sid)
                rc["visit"] = visit
                rc["density"] = density
                rc["is_primary_density"] = density == 0.20
                rc_rows.append(rc)

        except Exception as e:
            failures.append({
                "subject_key":sid,
                "visit":visit,
                "path":path,
                "error":str(e)
            })

    global_df = pd.DataFrame(global_rows)
    rc_df = pd.concat(rc_rows, ignore_index=True) if rc_rows else pd.DataFrame()
    fail_df = pd.DataFrame(failures)

    global_df.to_csv(OUT/"21_global_graph_metrics.csv", index=False)
    rc_df.to_csv(OUT/"22_rich_club_curves.csv", index=False)
    fail_df.to_csv(OUT/"23_graph_metric_failures.csv", index=False)

    summary = global_df.groupby(["group","visit","density"]).agg(
        n=("subject_key","nunique"),
        global_efficiency_mean=("global_efficiency","mean"),
        global_efficiency_sd=("global_efficiency","std"),
        char_path_mean=("char_path_length","mean"),
        char_path_sd=("char_path_length","std"),
        clustering_mean=("clustering","mean"),
        small_world_sigma_mean=("small_world_sigma","mean"),
        rich_club_norm_mean=("rich_club_phi_norm_mean","mean")
    ).reset_index()

    summary.to_csv(OUT/"24_group_visit_graph_summary.csv", index=False)

    print("\nPASS")
    print("Global metrics:", OUT/"21_global_graph_metrics.csv")
    print("Rich club:", OUT/"22_rich_club_curves.csv")
    print("Summary:", OUT/"24_group_visit_graph_summary.csv")
    print("Failures:", len(fail_df))

if __name__ == "__main__":
    main()
