"""
Interactive network visualisation of iterative hierarchical signed-graph clusters.

Run this file from the folder containing:
    signed_balance.py
    hierarchical_balance.py

Install dependencies:
    pip install numpy pandas networkx plotly scipy scikit-learn yfinance

Run:
    python plot_clusters.py

Optional:
    python plot_clusters.py --max-depth 3 --min-size 6
    python plot_clusters.py --edge-quantile 0.97 --min-degree 3
    python plot_clusters.py --output-prefix stock_network

Outputs one network-only HTML file per hierarchical level:
    signed_stock_network_level_1.html
    signed_stock_network_level_2.html
    signed_stock_network_level_3.html

Node colours represent the iterative hierarchical clusters.
Green edges are positive residual correlations; red edges are negative.
No sector labels, sector markers, tables, or heatmaps are used.
"""

import argparse

import networkx as nx
import numpy as np
import plotly.graph_objects as go

from signed_balance import load_returns, residual_correlation
from hierarchical_balance import build_tree, level_labels


CLUSTER_COLOURS = [
    "#2878B5", "#E07A27", "#269B72", "#A45AA5",
    "#C64E52", "#8C78B5", "#9A7B55", "#D16D9E",
    "#718096", "#B2A33A", "#3C8DAD", "#C17C5B",
]


def build_display_graph(C, tickers, edge_quantile=0.97, min_degree=3,
                        max_edges=None):
    """Build a readable signed network, while preventing isolated nodes.

    First retain edges above the global absolute-correlation quantile.
    Then add each node's strongest `min_degree` incident edges. The optional
    max_edges cap is applied only when it can be done without violating the
    minimum-degree guarantee; otherwise it is deliberately ignored.
    """
    C = np.asarray(C, dtype=float)
    n = len(tickers)

    iu, ju = np.triu_indices(n, k=1)
    weights = C[iu, ju]

    finite = np.isfinite(weights) & (np.abs(weights) > 1e-12)
    iu, ju, weights = iu[finite], ju[finite], weights[finite]

    if len(weights) == 0:
        raise ValueError("The residual correlation matrix contains no usable edges.")

    if not 0 <= edge_quantile < 1:
        raise ValueError("--edge-quantile must be in [0, 1).")

    cutoff = np.quantile(np.abs(weights), edge_quantile)
    selected = set(np.flatnonzero(np.abs(weights) >= cutoff).tolist())

    # Guarantee a minimum number of displayed connections per stock.
    min_degree = max(0, int(min_degree))
    for node in range(n):
        incident = np.flatnonzero((iu == node) | (ju == node))
        if len(incident) == 0:
            continue
        strongest = incident[
            np.argsort(np.abs(weights[incident]))[::-1][:min_degree]
        ]
        selected.update(strongest.tolist())

    selected = sorted(selected)

    # A hard edge cap could re-introduce isolated/low-degree nodes.
    if max_edges is not None and len(selected) > max_edges:
        print(
            f"Minimum-degree selection requires {len(selected)} edges; "
            f"not applying max_edges={max_edges}."
        )

    graph = nx.Graph()
    graph.add_nodes_from(range(n))

    for edge_idx in selected:
        i, j = int(iu[edge_idx]), int(ju[edge_idx])
        corr = float(weights[edge_idx])
        graph.add_edge(
            i, j,
            weight=abs(corr),
            correlation=corr,
        )

    return graph


def make_layout(graph, seed=7):
    """One common layout is reused at every hierarchy level."""
    return nx.spring_layout(
        graph,
        seed=seed,
        weight="weight",
        iterations=250,
        k=1.2 / np.sqrt(max(graph.number_of_nodes(), 1)),
    )


def make_network_figure(graph, positions, tickers, labels, level):
    """Create one network-only Plotly figure for a hierarchical level."""
    labels = np.asarray(labels)
    if len(labels) != len(tickers):
        raise ValueError("Cluster labels and ticker list have different lengths.")

    fig = go.Figure()

    # Draw signed edges in separate traces.
    edge_styles = [
        (True, "rgba(35, 150, 90, 0.32)", "Positive correlation"),
        (False, "rgba(210, 65, 65, 0.32)", "Negative correlation"),
    ]

    for positive, colour, name in edge_styles:
        xs, ys = [], []
        for i, j, data in graph.edges(data=True):
            corr = data["correlation"]
            if (corr > 0) == positive:
                xs.extend([positions[i][0], positions[j][0], None])
                ys.extend([positions[i][1], positions[j][1], None])

        if xs:
            fig.add_trace(go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=colour, width=1.1),
                name=name,
                hoverinfo="skip",
            ))

    # Stable cluster ordering makes colour assignment deterministic.
    cluster_ids = sorted(np.unique(labels), key=lambda value: str(value))
    colour_map = {
        cluster: CLUSTER_COLOURS[i % len(CLUSTER_COLOURS)]
        for i, cluster in enumerate(cluster_ids)
    }

    # One node trace per cluster provides a useful cluster legend.
    for cluster in cluster_ids:
        indices = np.flatnonzero(labels == cluster)
        x = [positions[int(i)][0] for i in indices]
        y = [positions[int(i)][1] for i in indices]
        names = [tickers[int(i)] for i in indices]
        degrees = [graph.degree(int(i)) for i in indices]

        fig.add_trace(go.Scatter(
            x=x,
            y=y,
            mode="markers+text",
            text=names,
            textposition="top center",
            textfont=dict(size=9),
            name=f"Cluster {cluster}",
            marker=dict(
                size=12,
                color=colour_map[cluster],
                line=dict(width=0.8, color="white"),
            ),
            customdata=np.column_stack([names, degrees]),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                f"Cluster: {cluster}<br>"
                "Displayed degree: %{customdata[1]}"
                "<extra></extra>"
            ),
        ))

    sizes = [int(np.sum(labels == cluster)) for cluster in cluster_ids]
    cluster_summary = ", ".join(
        f"{cluster}: {size}" for cluster, size in zip(cluster_ids, sizes)
    )

    isolated = [
        tickers[i] for i in range(len(tickers))
        if graph.degree(i) == 0
    ]

    fig.update_layout(
        title=dict(
            text=(
                f"Iterative signed stock network — Level {level}"
                f"<br><sup>{len(tickers)} stocks · "
                f"{graph.number_of_edges()} displayed edges · "
                f"{len(cluster_ids)} clusters</sup>"
            ),
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        width=1150,
        height=900,
        hovermode="closest",
        legend=dict(
            title="Hierarchical clusters",
            itemsizing="constant",
            groupclick="togglegroup",
        ),
        margin=dict(l=25, r=30, t=105, b=25),
        xaxis=dict(
            title="Force-directed layout (not geographic)",
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            scaleanchor="x",
            scaleratio=1,
        ),
        annotations=[
            dict(
                x=0.01, y=0.01, xref="paper", yref="paper",
                xanchor="left", yanchor="bottom",
                text=f"Cluster sizes — {cluster_summary}",
                showarrow=False,
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="rgba(100,100,100,0.25)",
                borderwidth=1,
                borderpad=5,
                font=dict(size=10),
            )
        ],
    )

    if isolated:
        print(f"Warning: {len(isolated)} isolated nodes: {', '.join(isolated)}")

    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Plot network maps for iterative hierarchical clusters."
    )
    parser.add_argument("--max-depth", type=int, default=3,
                        help="Maximum hierarchical depth (default: 3).")
    parser.add_argument("--min-size", type=int, default=6,
                        help="Minimum cluster size for a split (default: 6).")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Positive-edge scaling in hierarchical clustering.")
    parser.add_argument("--n-restarts", type=int, default=10)
    parser.add_argument("--null-simulations", type=int, default=50,
                        help="Number of null simulations per tested split.")
    parser.add_argument("--p-thresh", type=float, default=0.05)
    parser.add_argument("--test-root", action="store_true",
                        help="Also test the root split against the null.")
    parser.add_argument("--edge-quantile", type=float, default=0.97,
                        help="Global absolute-correlation quantile for edges.")
    parser.add_argument("--min-degree", type=int, default=3,
                        help="Guarantee at least this many displayed edges per stock.")
    parser.add_argument("--max-edges", type=int, default=None,
                        help="Optional cap; ignored if it would break min-degree.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-prefix", default="signed_stock_network")
    args = parser.parse_args()

    if args.max_depth < 1:
        parser.error("--max-depth must be at least 1.")

    print("Loading returns...")
    returns = load_returns()
    tickers = returns.columns.tolist()

    print(f"Computing residual correlations for {len(tickers)} stocks...")
    C = residual_correlation(returns)

    print("Building iterative hierarchical clusters...")
    leaf_paths, tree_log = build_tree(
        returns,
        max_depth=args.max_depth,
        min_size=args.min_size,
        alpha=args.alpha,
        n_restarts=args.n_restarts,
        B=args.null_simulations,
        p_thresh=args.p_thresh,
        test_root=args.test_root,
        seed=args.seed,
    )

    if leaf_paths.isna().any():
        missing = leaf_paths.index[leaf_paths.isna()].tolist()
        raise RuntimeError(
            "The hierarchical tree did not assign labels to: "
            + ", ".join(missing)
        )

    print("\nHierarchical split log:")
    print(tree_log.round(3).to_string(index=False))

    print("\nBuilding displayed network...")
    graph = build_display_graph(
        C,
        tickers,
        edge_quantile=args.edge_quantile,
        min_degree=args.min_degree,
        max_edges=args.max_edges,
    )

    positions = make_layout(graph)

    print(
        f"Network: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} edges."
    )
    degrees = dict(graph.degree())
    print(f"Minimum displayed degree: {min(degrees.values()) if degrees else 0}")

    # Generate a separate map for each requested hierarchy level.
    for level in range(1, args.max_depth + 1):
        labels = level_labels(leaf_paths, level)
        n_clusters = labels.nunique()

        # Do not write duplicate maps after the hierarchy has stopped splitting.
        if level > 1:
            previous = level_labels(leaf_paths, level - 1)
            if labels.equals(previous):
                print(
                    f"Level {level}: no further accepted splits; "
                    "stopping map generation."
                )
                break

        fig = make_network_figure(
            graph=graph,
            positions=positions,
            tickers=tickers,
            labels=labels.to_numpy(),
            level=level,
        )

        output = f"{args.output_prefix}_level_{level}.html"
        fig.write_html(output, include_plotlyjs=True)
        print(
            f"Saved {output} "
            f"({n_clusters} clusters, "
            f"{int(labels.value_counts().min())}–"
            f"{int(labels.value_counts().max())} stocks per cluster)."
        )

    print("\nDone. Open the generated HTML files in a browser.")


if __name__ == "__main__":
    main()
