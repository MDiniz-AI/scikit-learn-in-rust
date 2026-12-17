"""Word unigrams, configurable TF-IDF and sparse feature dictionaries."""
from collections.abc import Iterable, Mapping

import numpy as np

from . import _native
from ._base import _features, _integer, _Transformer, _unpack
from .preprocessing import _OneToOne


def _documents(docs):
    if hasattr(docs, "tocsr"):
        raise ValueError("Expected an iterable of documents, not a sparse matrix")
    if isinstance(docs, (str, bytes)):
        raise ValueError("Pass an iterable of documents, not a single string")
    return docs if isinstance(docs, list) else list(docs)


def _output(model, x, sparse):
    return _unpack(model.transform(x, sparse))


class _Text(_Transformer):
    _transformer = False
    _params: tuple[str, ...] = ("binary", "sparse_output")
    binary = False  # Older pickles always used occurrence counts.

    def __init__(self, *, binary=False, sparse_output=False):
        self.binary = binary
        self.sparse_output = sparse_output

    def _binary(self):
        if not isinstance(self.binary, (bool, np.bool_)):
            raise ValueError("Expected a boolean for binary")
        return bool(self.binary)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
        return tags

    def fit(self, raw_documents, y=None):
        self._binary()
        options = self._weighting() if self._weighted else None
        model = _native.Vocabulary(_documents(raw_documents), options)
        self.vocabulary_ = {term: i for i, term in enumerate(model.terms())}
        if self._weighted:
            self._store_idf(model)
        self._model = model
        return self

    def transform(self, raw_documents):
        model = self._fitted()
        binary = self._binary()
        return _unpack(model.transform(_documents(raw_documents), self.sparse_output, binary))

    def fit_transform(self, raw_documents, y=None):
        docs = _documents(raw_documents)
        return self.fit(docs).transform(docs)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self._fitted().terms(), dtype=object)


class CountVectorizer(_Text):
    """Count lowercase words of at least two characters, once per document if binary."""
    _weighted = False


class _Tfidf:
    _params: tuple[str, ...] = ("norm", "use_idf", "smooth_idf", "sublinear_tf", "sparse_output")

    def __init__(self, *, norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False,
                 sparse_output=False):
        self.norm, self.use_idf = norm, use_idf
        self.smooth_idf, self.sublinear_tf = smooth_idf, sublinear_tf
        self.sparse_output = sparse_output

    def _weighting(self):
        flags = (self.use_idf, self.smooth_idf, self.sublinear_tf)
        if not all(isinstance(flag, (bool, np.bool_)) for flag in flags):
            raise ValueError("Expected booleans for use_idf, smooth_idf and sublinear_tf")
        if self.norm is not None and not isinstance(self.norm, str):
            raise ValueError("Expected norm='l1', 'l2' or None")
        return (self.norm, *map(bool, flags))

    def _store_idf(self, model):
        if self.use_idf:
            self.idf_ = np.asarray(model.idf())
        else:
            self.__dict__.pop("idf_", None)


class TfidfVectorizer(_Tfidf, _Text):
    """Weight word counts or binary presence with optional IDF and row normalization."""
    _weighted = True
    _params = ("binary", *_Tfidf._params)

    def __init__(self, *, binary=False, norm="l2", use_idf=True, smooth_idf=True,
                 sublinear_tf=False, sparse_output=False):
        super().__init__(norm=norm, use_idf=use_idf, smooth_idf=smooth_idf,
                         sublinear_tf=sublinear_tf, sparse_output=sparse_output)
        self.binary = binary


class TfidfTransformer(_Tfidf, _OneToOne):
    """Weight nonnegative counts with optional log TF, IDF and L1 or L2 normalization."""
    _sparse_input = True

    def fit(self, X, y=None):
        x = _features(X)
        model = _native.Tfidf(x, self._weighting())
        self._store_idf(model)
        return self._store(model, x)

    def transform(self, X):
        return _output(self._fitted(), _features(X), self.sparse_output)


def _expanded_record(row, separator):
    """Map categorical values to numeric indicators; repeated tags count."""
    result = {}
    for key, value in row.items():
        if isinstance(value, Mapping):
            raise TypeError(f"Nested mappings are not supported for {key}")
        if isinstance(value, str) or isinstance(value, Iterable):
            for item in [value] if isinstance(value, str) else value:
                if not isinstance(item, str):
                    raise TypeError(f"Expected strings in the values for {key}")
                name = f"{key}{separator}{item}"
                result[name] = result.get(name, 0.) + 1.
        else:
            name = str(key)
            number = np.nan if value is None else float(value)
            result[name] = result[name] + number if name in result else number
    return result


class DictVectorizer(_Transformer):
    """Encode numeric features, categories and lists of tags. CSR by default."""
    _params = ("dtype", "separator", "sparse", "sort")

    def __init__(self, *, dtype=np.float64, separator="=", sparse=True, sort=True):
        self.dtype = dtype
        self.separator = separator
        self.sparse = sparse
        self.sort = sort

    def _encode(self, X, method, *args, fitting=False):
        if isinstance(X, Mapping):
            rows = [X]
        elif isinstance(X, (list, tuple)):
            rows = X
        else:
            # An iterator may refill and yield the same mapping each time.
            rows = [dict(row) for row in X]
        if not self.sort and fitting:
            rows = [_expanded_record(row, self.separator) for row in rows]
            names = list(dict.fromkeys(key for row in rows for key in row))
            return method(rows, *args), names
        try:
            # Let PyO3 unpack ordinary numeric dictionaries directly.
            return method(rows, *args), None
        except TypeError:
            expanded = [_expanded_record(row, self.separator) for row in rows]
            return method(expanded, *args), None

    def _finish(self, model, names, encoded=None):
        ordered = model.vocabulary()
        columns = None
        if names is None:
            names = ordered
        else:
            index = {key: j for j, key in enumerate(ordered)}
            columns = np.asarray([index[key] for key in names], dtype=np.intp)
        if encoded is not None:
            result = self._output(encoded, columns)
        self._model, self._columns = model, columns
        self.feature_names_ = names
        self.vocabulary_ = {name: i for i, name in enumerate(names)}
        self.n_features_in_ = len(names)
        return self if encoded is None else result

    def _output(self, encoded, columns):
        out = _unpack(encoded)
        if columns is not None:
            out = out[:, columns]
            if self.sparse:
                out.sort_indices()
        return out.astype(self.dtype, copy=False)

    def fit(self, X, y=None):
        model, names = self._encode(X, _native.DictVec, fitting=True)
        return self._finish(model, names)

    def fit_transform(self, X, y=None):
        (model, encoded), names = self._encode(X, _native.DictVec.fit_transform, self.sparse, fitting=True)
        return self._finish(model, names, encoded)

    def transform(self, X):
        encoded, _ = self._encode(X, self._fitted().transform, self.sparse)
        return self._output(encoded, self._columns)

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        return np.asarray(self.feature_names_, dtype=object)


class FeatureHasher(_Transformer):
    """Hash mappings, (name, value) pairs or sequences of names into fixed columns.

    Text names use UTF-8. Byte names are hashed directly. A string-valued
    pair contributes one to ``name=value``. Repeated keys are additive.
    """
    _requires_fit = False
    _params = ("n_features", "input_type", "dtype", "alternate_sign", "sparse_output")
    # Wrappers saved before the three options always used signed dictionaries.
    input_type = "dict"
    dtype = np.float64
    alternate_sign = True

    def __init__(self, n_features=2**20, *, input_type="dict", dtype=np.float64,
                 alternate_sign=True, sparse_output=True):
        self.n_features = n_features
        self.input_type = input_type
        self.dtype = dtype
        self.alternate_sign = alternate_sign
        self.sparse_output = sparse_output

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = self.input_type == "string"
        tags.input_tags.dict = self.input_type == "dict"
        return tags

    def _settings(self):
        width = _integer(self.n_features, "n_features", 1)
        if width > 2**31 - 1:
            raise ValueError("n_features must fit in a signed 32-bit integer")
        if not isinstance(self.input_type, str) or self.input_type not in ("dict", "pair", "string"):
            raise ValueError("input_type must be 'dict', 'pair' or 'string'")
        if not isinstance(self.alternate_sign, (bool, np.bool_)):
            raise ValueError("alternate_sign must be a boolean")
        dtype = np.dtype(self.dtype)
        if dtype.kind not in "biufc" or (self.sparse_output and dtype == np.float16):
            raise ValueError("Expected a numeric dtype supported by the output format")
        return width, dtype

    def fit(self, X=None, y=None):
        self._settings()
        return self

    def transform(self, raw_X):
        width, dtype = self._settings()
        (data, indices, offsets), shape = _native.hash_features(
            raw_X, width, self.input_type, bool(self.alternate_sign))
        # Each occurrence rounds separately. For example 1.9 + 1.9 in an
        # integer bucket is 1 + 1, not int(3.8).
        if dtype.kind in "iu" and data.size:
            limits = np.iinfo(dtype)
            if np.trunc(data.min()) < int(limits.min) or np.trunc(data.max()) >= int(limits.max) + 1:
                raise OverflowError("feature value is outside the requested integer dtype")
        data = data.astype(dtype, copy=False)
        if self.sparse_output:
            out = _unpack(((data, indices, offsets), shape))
            out.sum_duplicates()
            return out
        # Dense output is also available with NumPy alone.
        out = np.zeros(shape, dtype=dtype)
        rows = np.repeat(np.arange(shape[0]), np.diff(offsets.view(np.intp)))
        np.add.at(out, (rows, indices), data)
        return out


class HashingVectorizer(_Transformer):
    """Convert a collection of text documents to a matrix of token occurrences."""
    _params = ("n_features", "sparse_output")

    def __init__(self, *, n_features=2**20, sparse_output=True):
        self.n_features = n_features
        self.sparse_output = sparse_output

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return _unpack(_native.hash_text(_documents(X), int(self.n_features), bool(self.sparse_output)))


class PatchExtractor(_Transformer):
    """Extract 2D patches from a single-channel image."""
    _params = ("patch_size",)

    def __init__(self, *, patch_size=None):
        self.patch_size = patch_size

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        img = np.asarray(X, dtype=np.float64)
        if img.ndim == 3 and img.shape[0] == 1:
            img = img[0]
        if img.ndim != 2:
            raise ValueError("Expected a 2D image")
        if self.patch_size is None:
            h, w = max(1, img.shape[0] // 2), max(1, img.shape[1] // 2)
        else:
            h, w = int(self.patch_size[0]), int(self.patch_size[1])
        return _native.extract_patches(img, (h, w))
