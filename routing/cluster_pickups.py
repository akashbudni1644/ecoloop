"""Group pickup requests by location with K-Means so one truck serves one cluster."""
import pandas as pd
from sklearn.cluster import KMeans


def cluster_pickups(df, n_clusters=3):
    n = min(n_clusters, len(df))
    km = KMeans(n_clusters=n, n_init=10, random_state=0)
    out = df.copy()
    out["cluster"] = km.fit_predict(out[["lat", "lon"]])
    return out


def order_stops(cluster_df):
    """Greedy nearest-neighbour ordering of stops inside one cluster."""
    pts = cluster_df.reset_index(drop=True)
    left = list(range(len(pts)))
    route = [left.pop(0)]
    while left:
        last = pts.loc[route[-1]]
        nxt = min(left, key=lambda i: (pts.loc[i, "lat"] - last["lat"]) ** 2
                                      + (pts.loc[i, "lon"] - last["lon"]) ** 2)
        left.remove(nxt)
        route.append(nxt)
    return pts.loc[route]


def summarise(df):
    return (df.groupby("cluster")
              .agg(requests=("id", "count"), items=("quantity", "sum"),
                   lat=("lat", "mean"), lon=("lon", "mean"))
              .reset_index())


if __name__ == "__main__":
    data = pd.read_csv("data/sample_pickups.csv")
    clustered = cluster_pickups(data)
    print(summarise(clustered).round(4).to_string(index=False))
    for c, grp in clustered.groupby("cluster"):
        print(f"\nCluster {c} stop order (request ids):",
              list(order_stops(grp)["id"]))
