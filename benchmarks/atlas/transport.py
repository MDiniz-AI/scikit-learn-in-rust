"""Pickup-time regression on the pinned NYC Yellow Taxi January edition."""
from .case import Case


def taxi(path, info):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as parquet
    from sklearn.preprocessing import OneHotEncoder

    columns = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID"]
    data = parquet.read_table(path, columns=columns, use_threads=False).to_pandas(use_threads=False)
    if len(data) != 2_964_624:
        raise ValueError("unexpected January 2024 Taxi trip count")
    pickup, dropoff, zone = (data[name] for name in columns)
    start, cutoff, end = map(pd.Timestamp, ("2024-01-01", "2024-01-25", "2024-02-01"))
    minutes = (dropoff - pickup).dt.total_seconds() / 60

    in_month = pickup.ge(start) & pickup.lt(end)
    valid = in_month & minutes.gt(0) & minutes.le(1440) & zone.gt(0)
    embargo = valid & pickup.lt(cutoff) & dropoff.ge(cutoff)
    train = valid & pickup.lt(cutoff) & ~embargo
    test = valid & pickup.ge(cutoff)
    if not train.any() or not test.any() or not dropoff[train].lt(cutoff).all():
        raise ValueError("Taxi requires nonempty partitions and a point-in-time embargo")

    def features(rows):
        return np.column_stack((zone[rows], pickup[rows].dt.dayofweek, pickup[rows].dt.hour))

    encoder = OneHotEncoder(handle_unknown="ignore")
    x = encoder.fit_transform(features(train))
    q = encoder.transform(features(test))
    y, truth = minutes[train].to_numpy(), minutes[test].to_numpy()
    by_zone = minutes[train].groupby(zone[train]).median()
    control = zone[test].map(by_zone).fillna(np.median(y)).to_numpy()
    source = dict(info, split="Jan 25–31 pickup holdout; training labels end before Jan 25",
                  raw_rows=len(data), excluded_pickup_outside_month=int((~in_month).sum()),
                  excluded_invalid=int((in_month & ~valid).sum()), excluded_embargo=int(embargo.sum()),
                  queries_with_unseen_pickup_zone=int((~zone[test].isin(by_zone.index)).sum()))
    yield Case("taxi", "ridge", "mae", x, y, q, truth, source,
               naive=float(np.mean(np.abs(truth - control))))
