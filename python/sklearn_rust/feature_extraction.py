"""Vocabulary models, configurable TF-IDF and streamed feature hashing."""
from collections.abc import Iterable, Mapping

import numpy as np

from . import _native
from ._base import _features, _integer, _not_fitted, _Transformer, _unpack
from ._text_analysis import WORD_PATTERN, _DocumentAnalysis
from ._vocabulary import _declared_terms, _Text
from .preprocessing import Normalizer, _OneToOne


def _output(model, x, sparse):
    return _unpack(model.transform(x, sparse))


class CountVectorizer(_Text):
    """Count text windows in learned or declared columns. Dense int64 by default."""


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

    def __init__(self, *, input="content", encoding="utf-8", decode_error="strict",
                 strip_accents=None, lowercase=True, preprocessor=None, tokenizer=None,
                 stop_words=None, token_pattern=WORD_PATTERN, ngram_range=(1, 1),
                 analyzer="word", max_df=1.0, min_df=1, max_features=None, vocabulary=None,
                 binary=False, dtype=np.float64, norm="l2", use_idf=True, smooth_idf=True,
                 sublinear_tf=False, sparse_output=False):
        _Text.__init__(self, input=input, encoding=encoding, decode_error=decode_error,
                       strip_accents=strip_accents, lowercase=lowercase, preprocessor=preprocessor,
                       tokenizer=tokenizer, stop_words=stop_words, token_pattern=token_pattern,
                       ngram_range=ngram_range, analyzer=analyzer, max_df=max_df, min_df=min_df,
                       max_features=max_features, vocabulary=vocabulary, binary=binary, dtype=dtype,
                       sparse_output=sparse_output)
        self.norm, self.use_idf = norm, use_idf
        self.smooth_idf, self.sublinear_tf = smooth_idf, sublinear_tf

    @property
    def idf_(self):
        if "idf_" not in self.__dict__:
            raise _not_fitted()
        return self.__dict__["idf_"]

    @idf_.setter
    def idf_(self, value):
        settings = self._weighting()
        if not self.use_idf:
            raise ValueError("`idf_` cannot be set when `user_idf=False`.")
        terms = _declared_terms(self.vocabulary)
        fixed = terms is not None
        if not fixed:
            terms = self._fitted().terms()
        idf = np.asarray(value)
        if idf.shape != (len(terms),) or idf.dtype.kind not in "fiu":
            raise ValueError("Expected one inverse document frequency per term")
        idf = idf.astype(np.float32 if np.dtype(self.dtype) == np.float32 else np.float64)
        model = _native.Vocabulary.declared(terms, (settings, idf))
        self._publish(model, fixed, idf)

    @property
    def _tfidf(self):
        """Expose the fitted weighting without copying its state on every fit."""
        model = self._fitted()
        norm, use, smooth, log = model.weighting()
        transformer = TfidfTransformer(norm=norm, use_idf=use, smooth_idf=smooth, sublinear_tf=log,
                                       sparse_output=self.sparse_output)
        transformer._model = model.tfidf()
        transformer.n_features_in_ = len(self.vocabulary_)
        if use:
            transformer.idf_ = self.idf_
        return transformer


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
        return self._transform(raw_X, binary=False)

    def _transform(self, raw_X, *, binary):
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
            if binary:
                out.data.fill(1)
            return out
        # Dense output is also available with NumPy alone.
        out = np.zeros(shape, dtype=dtype)
        rows = np.repeat(np.arange(shape[0]), np.diff(offsets.view(np.intp)))
        if binary:
            # Occupied columns include those whose signed sum would be zero.
            out[rows, indices] = 1
        else:
            np.add.at(out, (rows, indices), data)
        return out


class HashingVectorizer(_DocumentAnalysis, _Transformer):
    """Hash word or character windows without learning a vocabulary.

    Binary mode counts occupied columns *after* collisions. The default
    tokenizer shares the Rust word vectorizers' Unicode boundaries.
    """
    _requires_fit = False
    alternate_sign = True
    binary = False
    norm = "l2"
    dtype = np.float64

    def __init__(self, *, input="content", encoding="utf-8", decode_error="strict",
                 strip_accents=None, lowercase=True, preprocessor=None, tokenizer=None,
                 stop_words=None, token_pattern=WORD_PATTERN, ngram_range=(1, 1),
                 analyzer="word", n_features=2**20, binary=False, norm="l2",
                 alternate_sign=True, dtype=np.float64, sparse_output=True):
        self.input = input
        self.encoding = encoding
        self.decode_error = decode_error
        self.strip_accents = strip_accents
        self.lowercase = lowercase
        self.preprocessor = preprocessor
        self.tokenizer = tokenizer
        self.stop_words = stop_words
        self.token_pattern = token_pattern
        self.ngram_range = ngram_range
        self.analyzer = analyzer
        self.n_features = n_features
        self.binary = binary
        self.norm = norm
        self.alternate_sign = alternate_sign
        self.dtype = dtype
        self.sparse_output = sparse_output

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
        return tags

    def _settings(self):
        self._validate_analysis()
        if self.norm not in ("l1", "l2", None):
            raise ValueError("Expected norm='l1', 'l2' or None")
        for key in ("binary", "lowercase"):
            if not isinstance(getattr(self, key), (bool, np.bool_)):
                raise ValueError(f"{key} must be boolean")
        hasher = FeatureHasher(self.n_features, input_type="string", dtype=self.dtype,
                               alternate_sign=self.alternate_sign, sparse_output=self.sparse_output)
        width, dtype = hasher._settings()
        if self.norm is not None and dtype.kind == "c":
            raise ValueError("Complex data not supported for normalization")
        return hasher, width, dtype

    def partial_fit(self, X, y=None):
        self._settings()
        return self

    def fit(self, X, y=None):
        self._check_documents(X)
        self._settings()
        self._warn_unused()
        return self

    def transform(self, X):
        self._check_documents(X)
        hasher, width, dtype = self._settings()
        documents, analyze = self._document_stream(X)
        if dtype == np.float64 and isinstance(analyze, _native.TextWindows):
            settings = bool(self.alternate_sign), bool(self.binary), self.norm
            return _unpack(analyze.hash(documents, width, bool(self.sparse_output), settings))
        # Callables supply their own tokens. Narrow dtypes must round each
        # occurrence before addition, just as in the feature-pair API.
        counts = hasher._transform(map(analyze, documents), binary=self.binary)
        if self.norm is None:
            return counts
        if dtype == np.float32 and self.norm == "l2":
            if self.sparse_output:
                _native.TextWindows.normalize_float32(counts.data, counts.indptr.astype(np.uintp, copy=False))
            else:
                offsets = np.arange(counts.shape[0] + 1, dtype=np.uintp) * width
                _native.TextWindows.normalize_float32(counts.ravel(), offsets)
            return counts
        return Normalizer(norm=self.norm, copy=False).transform(counts)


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
