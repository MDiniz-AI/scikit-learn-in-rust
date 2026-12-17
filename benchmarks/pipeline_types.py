"""CPython 3.12: mypy --follow-imports=silent benchmarks/pipeline_types.py"""
from typing import assert_type

import numpy as np
from numpy.typing import NDArray
from sklearn_rust import ColumnTransformer, OrdinalEncoder, PatchExtractor, Pipeline
from sklearn_rust.compose import ColumnLineage, PartialColumns


class NamedPipeline(Pipeline):
    pass


model = NamedPipeline([("encode", OrdinalEncoder())])
fitted = model.set_params(encode__handle_unknown="use_encoded_value",
                          encode__unknown_value=-1).fit([["Oslo"], ["Espoo"]])
assert_type(fitted, NamedPipeline)
assert_type(fitted.get_feature_names_out(["city"]), NDArray[np.object_])

columns = ColumnTransformer([], remainder="drop").set_params(remainder="passthrough").fit([[3]])
assert_type(columns, ColumnTransformer)
assert_type(columns.lineage_[0], ColumnLineage)
assert_type(columns.inverse_transform([[4]]), NDArray[np.object_])
part = columns.inverse_transform([[4]], partial=True)
assert_type(part, PartialColumns)
assert_type(part.missing, NDArray[np.bool_])
assert_type(part.reasons, dict[int, str])


class Windows(PatchExtractor):
    pass


images = np.arange(18).reshape(2, 3, 3)
patches = Windows(patch_size=(2, 2)).set_params(max_patches=2, random_state=0).fit(images)
assert_type(patches, Windows)
assert_type(patches.transform(images), NDArray[np.float64])
assert_type(patches.fit_transform(images), NDArray[np.float64])
