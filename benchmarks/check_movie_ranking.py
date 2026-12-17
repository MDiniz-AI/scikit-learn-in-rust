"""Independently reconstruct two full-catalogue rankings from the cached MovieLens ZIP."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix


ARCHIVE = Path("target/datasets/movielens/ml-25m.zip")
PIN = "8b21cfb7eb1706b4ec0aac894368d90acf26ebdfb6aced3ebd4ad5bd1eb9c6aa"
CUTOFF = 1546300800


def ratings():
    """The archive pin fixes the CSV format, numeric ranges and number of rows."""
    checksum = sha256()
    with ARCHIVE.open("rb") as raw:
        for block in iter(lambda: raw.read(1 << 20), b""):
            checksum.update(block)
    if checksum.hexdigest() != PIN:
        raise ValueError("unexpected MovieLens archive")
    with ZipFile(ARCHIVE) as archive, archive.open("ml-25m/ratings.csv") as source:
        if source.readline().strip() != b"userId,movieId,rating,timestamp":
            raise ValueError("unexpected ratings header")
        while lines := source.readlines(8 << 20):
            batch = np.fromstring(b" ".join(lines).replace(b",", b" "), sep=" ").reshape(-1, 4)
            batch[:, 2] *= 2  # half-stars
            yield batch.astype("<u4")


def matrix(rows, shape):
    # Use original IDs as row and column indices. A repeated rating is
    # still just one observed (or liked) user–movie pair.
    users, movies = rows[:, :2].T
    matrix = csr_matrix((np.ones(len(rows), dtype=np.float32), (users, movies)), shape=shape)
    matrix.data.fill(1)
    return matrix


def split():
    training = sha256()
    past, future = [], []
    for block in ratings():
        before = block[:, 3] < CUTOFF
        past.append(block[before])
        future.append(block[~before])
        training.update(past[-1].tobytes())
    train, later = np.concatenate(past), np.concatenate(future)
    del past, future
    if len(train) + len(later) != 25_000_095:
        raise ValueError("incomplete ratings")
    shape = tuple(np.maximum(train[:, :2].max(axis=0), later[:, :2].max(axis=0)) + 1)
    seen = matrix(train, shape)
    known = seen.getnnz(axis=0) > 0
    catalog = np.flatnonzero(known).astype("<u4")
    positives = train[train[:, 2] >= 8]
    likes = matrix(positives, shape)
    # Ordering a packed (time, movie) key breaks ties in opposite directions
    # for the last training like and the first eligible holdout like.
    def key(rows):
        return (rows[:, 3].astype(np.uint64) << 32) | rows[:, 1]

    last = np.zeros(shape[0], dtype=np.uint64)
    np.maximum.at(last, positives[:, 0], key(positives))
    anchor = last.astype("<u4")
    active = len(np.unique(later[:, 0]))
    future_likes = later[later[:, 2] >= 8]
    u, m = future_likes[:, :2].T
    eligible = known[m] & (np.asarray(seen[u, m]).ravel() == 0)
    first = np.full(shape[0], np.iinfo(np.uint64).max, dtype=np.uint64)
    np.minimum.at(first, u[eligible], key(future_likes[eligible]))
    users = np.flatnonzero(first != np.iinfo(np.uint64).max)
    targets = first[users].astype("<u4")
    queries = np.column_stack((users, targets, first[users] >> 32)).astype("<u4")
    summary = dict(
        cutoff=CUTOFF, train_rows=len(train), future_rows=len(later),
        catalog_size=len(catalog), active_users=active, eligible=len(users),
        no_target=active - len(users), cold_users=int((seen.getnnz(axis=1)[users] == 0).sum()),
        no_past_likes=int((anchor[users] == 0).sum()),
        future_likes_outside_catalog=int((~known[m]).sum()),
        train_sha256=training.hexdigest(), catalog_sha256=sha256(catalog.tobytes()).hexdigest(),
        queries_sha256=sha256(queries.tobytes()).hexdigest(),
    )
    return summary, seen, likes, catalog, users, targets, anchor[users]


def audit(report):
    summary, seen, likes, catalog, users, targets, anchors = split()
    if any(report["split"][k] != v for k, v in summary.items()):
        raise ValueError("split counts or hashes differ")
    print("Matched three split hashes and all counts:", len(users), "users,", len(catalog), "movies")
    popular = likes.getnnz(axis=0).astype(np.float32)
    warm = anchors != 0
    by_item = likes.T.tocsr()
    baseline = None
    for method in ("popularity", "item_cosine"):
        covered = set()
        ordered = sha256()
        ranks = []
        metrics = []
        # Matrix multiplication counts common fans, independently of the
        # native inverted-list scorer. Bound temporary rows to one block.
        for start in range(0, len(users), 32):
            group = slice(start, start + 32)
            if method == "item_cosine":
                overlap = (by_item[anchors[group]] @ likes).toarray()
            for j, user in enumerate(users[group]):
                i = start + j
                if method == "item_cosine" and warm[i]:
                    scores = overlap[j] / np.sqrt(popular[anchors[i]] * np.maximum(popular, 1))
                else:
                    scores = popular
                rated = seen.indices[seen.indptr[user]:seen.indptr[user + 1]]
                candidates = np.setdiff1d(catalog, rated, assume_unique=True)
                # Start with ascending movie IDs; a stable *full* sort
                # preserves that order for every score tie.
                top = candidates[np.argsort(-scores[candidates], kind="stable")[:10]]
                covered.update(top)
                ordered.update(np.asarray([len(top), *top], dtype="<u4").tobytes())
                match = np.flatnonzero(top == targets[i])
                rank = int(match[0]) + 1 if len(match) else 0
                ranks.append(rank)
                metrics.append([bool(rank) / len(top), bool(rank), 1 / np.log2(rank + 1) if rank else 0])
        scores = np.asarray(metrics)
        expected = report[method]
        if len(covered) != expected["recommended_items"] or int(warm.sum()) != expected["warm_users"]:
            raise ValueError(f"{method}: different coverage or warm cohort")
        for name, actual in [("macro", scores.mean(axis=0)), ("warm", scores[warm].mean(axis=0)),
                             ("coverage", len(covered) / len(catalog))]:
            np.testing.assert_allclose(actual, expected[name], atol=1e-13, rtol=0, err_msg=method)
        counts = np.bincount(ranks, minlength=11).tolist()
        print(method, "miss and rank counts", counts, "ordered SHA-256", ordered.hexdigest())
        if baseline is None:
            baseline = scores
        if "k" in report:  # The first report predates the ordered fingerprints.
            if ordered.hexdigest() != expected["ordered_sha256"] or counts != expected["rank_counts"]:
                raise ValueError(f"{method}: different top lists or ranks")
            np.testing.assert_allclose(scores[~warm].mean(axis=0), expected["no_past_likes"],
                                       atol=1e-13, rtol=0)
            np.testing.assert_array_equal(scores[~warm], baseline[~warm])
            hits = scores[:, 1] - baseline[:, 1]
            if (np.sum(hits > 0) != expected["gained_hits"]
                    or np.sum(hits < 0) != expected["lost_hits"]):
                raise ValueError(f"{method}: different users gained or lost a hit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    audit(json.loads(parser.parse_args().report.read_bytes()))
