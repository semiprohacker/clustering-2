"""
Root-Cause Ticket Clustering Pipeline
--------------------------------------
Fully offline. No LLM required (local or remote) - clusters are named using
the ticket text itself, not a generative model.

Requires:
    pip install scikit-learn pandas joblib numpy

Expected input columns:
    short_description, description, resolution_notes, service
(rename in preprocess()/filter_skipped_tickets() if your export differs)
"""

import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import HDBSCAN
from sklearn.metrics.pairwise import cosine_distances

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SYMPTOM_WEIGHT = 0.4          # short_description + description
RESOLUTION_WEIGHT = 0.6       # resolution_notes - root cause lives mostly here
SVD_COMPONENTS = 100
MIN_CLUSTER_SIZE = 15
SKIP_SERVICE_KEYWORD = "distribution"  # tickets with this in 'service' are always skipped

DOMAIN_STOPWORDS = [
    "ticket", "please", "kindly", "regards", "issue", "thanks", "thank",
    "hi", "hello", "team", "request", "requesting", "dear", "sir", "madam",
]

PII_PATTERNS = [
    (re.compile(r"[\w\.-]+@[\w\.-]+\.\w+"), "<EMAIL>"),
    (re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"), "<IP>"),
    (re.compile(r"\bEMP\d{4,}\b", re.IGNORECASE), "<EMPID>"),
]


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.strip()
    for pattern, replacement in PII_PATTERNS:
        text = pattern.sub(replacement, text)
    text = re.sub(r"regards,?.*$", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def filter_skipped_tickets(df: pd.DataFrame, service_col: str = "service") -> pd.DataFrame:
    """Always drop tickets whose 'service' column contains 'distribution' (case-insensitive)."""
    if service_col not in df.columns:
        return df
    mask = ~df[service_col].astype(str).str.contains(SKIP_SERVICE_KEYWORD, case=False, na=False)
    skipped = int((~mask).sum())
    if skipped:
        print(f"Skipping {skipped} ticket(s) with '{SKIP_SERVICE_KEYWORD}' in '{service_col}'")
    return df[mask].reset_index(drop=True)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = filter_skipped_tickets(df)
    df = df.copy()
    df["symptom_text"] = (
        df["short_description"].fillna("") + " " + df["description"].fillna("")
    ).apply(clean_text)
    df["resolution_text"] = df["resolution_notes"].fillna("").apply(clean_text)
    df["has_resolution"] = df["resolution_text"].str.len() > 0
    return df


# ---------------------------------------------------------------------------
# TicketClusterer
# ---------------------------------------------------------------------------
class TicketClusterer:
    def __init__(
        self,
        symptom_weight: float = SYMPTOM_WEIGHT,
        resolution_weight: float = RESOLUTION_WEIGHT,
        svd_components: int = SVD_COMPONENTS,
        min_cluster_size: int = MIN_CLUSTER_SIZE,
    ):
        self.symptom_weight = symptom_weight
        self.resolution_weight = resolution_weight
        self.svd_components = svd_components
        self.min_cluster_size = min_cluster_size

        self.symptom_vectorizer = TfidfVectorizer(
            max_features=3000, ngram_range=(1, 2), stop_words=DOMAIN_STOPWORDS
        )
        self.resolution_vectorizer = TfidfVectorizer(
            max_features=3000, ngram_range=(1, 2), stop_words=DOMAIN_STOPWORDS
        )
        self.reducer = None
        self.clusterer = HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")

        self.cluster_names_ = {}
        self.cluster_centroids_ = {}
        self._train_reduced = None

    # --- feature building ---------------------------------------------------
    def _build_vectors(self, df: pd.DataFrame, fit: bool = False):
        if fit:
            symptom_vec = self.symptom_vectorizer.fit_transform(df["symptom_text"])
            resolution_vec = self.resolution_vectorizer.fit_transform(df["resolution_text"])
        else:
            symptom_vec = self.symptom_vectorizer.transform(df["symptom_text"])
            resolution_vec = self.resolution_vectorizer.transform(df["resolution_text"])

        return np.hstack([
            symptom_vec.toarray() * self.symptom_weight,
            resolution_vec.toarray() * self.resolution_weight,
        ])

    # --- training -------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> pd.DataFrame:
        df = preprocess(df)
        vectors = self._build_vectors(df, fit=True)

        n_components = min(self.svd_components, vectors.shape[1] - 1, vectors.shape[0] - 1)
        self.reducer = TruncatedSVD(n_components=max(n_components, 2), random_state=42)
        reduced = self.reducer.fit_transform(vectors)

        labels = self.clusterer.fit_predict(reduced)
        df["cluster"] = labels

        self._train_reduced = reduced
        self.cluster_centroids_ = self._compute_medoids(df, reduced)
        self.cluster_names_ = self._name_clusters(df)

        df["cluster_name"] = df["cluster"].map(self.cluster_names_).fillna("Unclustered / Needs Review")
        return df

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df)

    # --- medoid + naming --------------------------------------------------
    def _compute_medoids(self, df: pd.DataFrame, reduced: np.ndarray) -> dict:
        """For each cluster, find the ticket closest to the cluster's centroid (its medoid)."""
        medoids = {}
        for cluster_id in sorted(set(df["cluster"])):
            if cluster_id == -1:
                continue
            idx = df.index[df["cluster"] == cluster_id].to_numpy()
            points = reduced[idx]
            centroid = points.mean(axis=0, keepdims=True)
            dists = cosine_distances(points, centroid).ravel()
            medoids[cluster_id] = idx[dists.argmin()]
        return medoids

    def _name_clusters(self, df: pd.DataFrame) -> dict:
        """
        Auto-name each cluster using the short_description of its medoid ticket.
        No LLM involved: short_description is already a concise, human-written
        phrase (e.g. "Account was not active"), so the most representative
        real ticket in the cluster makes a better name than a bag of TF-IDF terms.
        """
        names = {}
        for cluster_id, medoid_idx in self.cluster_centroids_.items():
            raw = str(df.loc[medoid_idx, "short_description"]).strip()
            names[cluster_id] = self._tidy_name(raw, cluster_id)
        return names

    @staticmethod
    def _tidy_name(raw_name: str, cluster_id: int) -> str:
        if not raw_name:
            return f"Cluster {cluster_id}"
        name = re.sub(r"\s+", " ", raw_name).strip()
        return name[0].upper() + name[1:] if name else f"Cluster {cluster_id}"

    def rename_cluster(self, cluster_id: int, new_name: str) -> None:
        """Manual override once you've eyeballed a cluster and want a cleaner label."""
        self.cluster_names_[cluster_id] = new_name

    def top_terms_per_cluster(self, df: pd.DataFrame, top_n: int = 8) -> dict:
        """c-TF-IDF style top distinguishing terms per cluster - use to sanity-check auto-names."""
        cluster_docs, cluster_ids = [], []
        for cluster_id in sorted(set(df["cluster"])):
            if cluster_id == -1:
                continue
            text = " ".join(df.loc[df["cluster"] == cluster_id, "resolution_text"])
            cluster_docs.append(text)
            cluster_ids.append(cluster_id)

        if not cluster_docs:
            return {}

        vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), stop_words=DOMAIN_STOPWORDS)
        matrix = vectorizer.fit_transform(cluster_docs)
        terms = np.array(vectorizer.get_feature_names_out())

        result = {}
        for row, cluster_id in zip(matrix.toarray(), cluster_ids):
            top_idx = row.argsort()[::-1][:top_n]
            result[cluster_id] = list(terms[top_idx])
        return result

    def exemplars(self, df: pd.DataFrame, cluster_id: int, n: int = 5) -> pd.DataFrame:
        """Return the n tickets closest to a cluster's medoid, for manual review."""
        medoid_idx = self.cluster_centroids_[cluster_id]
        cluster_rows = df[df["cluster"] == cluster_id]
        cluster_idx = cluster_rows.index.to_numpy()
        points = self._train_reduced[cluster_idx]
        medoid_point = self._train_reduced[medoid_idx].reshape(1, -1)
        dists = cosine_distances(points, medoid_point).ravel()
        order = dists.argsort()[:n]
        return cluster_rows.iloc[order][["short_description", "resolution_notes"]]

    # --- inference on new data ------------------------------------------------
    def predict(self, df: pd.DataFrame, distance_threshold: float = 0.35) -> pd.DataFrame:
        """
        Assign new tickets to the nearest existing cluster (by medoid distance).
        HDBSCAN has no native predict(), so this is the nearest-medoid workaround.
        Anything past distance_threshold is flagged for review instead of
        force-assigned to the least-bad existing cluster.
        """
        df = preprocess(df)
        if df.empty or not self.cluster_centroids_:
            df["cluster"] = -1
            df["cluster_name"] = "Unclustered / Possible New Root Cause"
            df["distance_to_cluster"] = np.nan
            return df

        vectors = self._build_vectors(df, fit=False)
        reduced = self.reducer.transform(vectors)

        medoid_ids = list(self.cluster_centroids_.keys())
        medoid_points = np.vstack([self._train_reduced[self.cluster_centroids_[c]] for c in medoid_ids])

        dists = cosine_distances(reduced, medoid_points)
        nearest_idx = dists.argmin(axis=1)
        nearest_dist = dists.min(axis=1)

        assigned_clusters, assigned_names = [], []
        for i, d in zip(nearest_idx, nearest_dist):
            if d > distance_threshold:
                assigned_clusters.append(-1)
                assigned_names.append("Unclustered / Possible New Root Cause")
            else:
                cid = medoid_ids[i]
                assigned_clusters.append(cid)
                assigned_names.append(self.cluster_names_.get(cid, f"Cluster {cid}"))

        df["cluster"] = assigned_clusters
        df["cluster_name"] = assigned_names
        df["distance_to_cluster"] = nearest_dist
        return df

    # --- persistence ------------------------------------------------------
    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "TicketClusterer":
        return joblib.load(path)


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # --- train on historical tickets ---
    historical = pd.read_csv("historical_tickets.csv")
    clusterer = TicketClusterer()
    trained_df = clusterer.fit(historical)

    print("Discovered clusters:")
    for cid, name in clusterer.cluster_names_.items():
        count = int((trained_df["cluster"] == cid).sum())
        print(f"  [{cid}] {name}  ({count} tickets)")

    # sanity-check the auto-generated name for one cluster
    if clusterer.cluster_names_:
        sample_cluster_id = list(clusterer.cluster_names_.keys())[0]
        print("\nTop terms:", clusterer.top_terms_per_cluster(trained_df)[sample_cluster_id])
        print("\nExemplar tickets:")
        print(clusterer.exemplars(trained_df, sample_cluster_id))

        # manual rename if the auto-name isn't quite right, e.g.:
        # clusterer.rename_cluster(sample_cluster_id, "Account was not active")

    clusterer.save("ticket_clusterer.joblib")

    # --- run on new tickets ---
    new_tickets = pd.read_csv("new_tickets.csv")
    loaded = TicketClusterer.load("ticket_clusterer.joblib")
    predictions = loaded.predict(new_tickets)
    print(predictions[["short_description", "cluster_name", "distance_to_cluster"]])