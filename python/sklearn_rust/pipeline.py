"""Pipeline and FeatureUnion estimators."""
import copy
import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._base import (_Estimator, _estimator_type_of, _feature_block, _fit_transform,
                    _input_names, _not_fitted, _pairwise_input_of, _stack_blocks, _stack_names,
                    _tags_of, _Transformer, _transform_names, _wrapped_is_fitted)


class Pipeline(_Estimator):
    """Sequentially apply a list of transforms and a final estimator."""
    _params = ("steps",)

    def __init__(self, steps):
        self.steps = steps

    @property
    def _estimator_type(self):
        return _estimator_type_of(self.steps[-1][1]) if self.steps else None

    @property
    def _pairwise_input(self):
        return _pairwise_input_of(self.steps[0][1]) if self.steps else False

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        steps = [step for _, step in self.steps if step is not None and step != "passthrough"]
        tags.input_tags.sparse = all(_tags_of(step).input_tags.sparse for step in steps)
        final = self.steps[-1][1] if self.steps else None
        if final is not None and final != "passthrough":
            last = _tags_of(final)
            tags.target_tags.multi_output = last.target_tags.multi_output
            tags.transformer_tags = copy.deepcopy(last.transformer_tags)
            tags.classifier_tags = copy.deepcopy(last.classifier_tags)
            tags.regressor_tags = copy.deepcopy(last.regressor_tags)
        return tags

    def __sklearn_is_fitted__(self) -> bool:
        for _, step in reversed(self.steps):
            if step != "passthrough":
                return step is None or _wrapped_is_fitted(step)
        return True

    @property
    def classes_(self):
        """Labels in the final classifier's probability-column order."""
        if not self.steps:
            raise AttributeError("Empty pipeline has no classes_")
        return self.steps[-1][1].classes_

    # Unlike estimators that use _store, a pipeline delegates its width and cannot set it.
    @property
    def n_features_in_(self) -> int:  # type: ignore[override]
        """Input width before the first transformation."""
        if not self.steps:
            raise AttributeError("Empty pipeline has no n_features_in_")
        return self.steps[0][1].n_features_in_

    @property
    def feature_names_in_(self):
        if not self.steps:
            raise AttributeError("Empty pipeline has no feature_names_in_")
        return self.steps[0][1].feature_names_in_

    @property
    def named_steps(self):
        return dict(self.steps)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> ArrayLike | None:
        """Pass each step's output names to the next transformer."""
        names = input_features
        for name, step in self.steps:
            if step is not None and step != "passthrough":
                names = _transform_names(name, step, names)
        return names

    def _fit_transform_steps(self, X, y=None):
        Xt = X
        for _, step in self.steps[:-1]:
            if step is None or step == "passthrough":
                continue
            Xt = _fit_transform(step, Xt, y)
        return Xt

    def fit(self, X, y=None):
        Xt = self._fit_transform_steps(X, y)
        final = self.steps[-1][1]
        if final is not None and final != "passthrough":
            final.fit(Xt, y)
        return self

    def _transform_prefix(self, X):
        Xt = X
        for _, step in self.steps[:-1]:
            if step is None or step == "passthrough":
                continue
            Xt = step.transform(Xt)
        return Xt

    def predict(self, X):
        return self.steps[-1][1].predict(self._transform_prefix(X))

    def _response(self, name):
        if not self.steps or not hasattr(self.steps[-1][1], name):
            raise AttributeError(f"The final estimator has no {name}")
        return lambda X: getattr(self.steps[-1][1], name)(self._transform_prefix(X))

    @property
    def predict_proba(self):
        return self._response("predict_proba")

    @property
    def predict_log_proba(self):
        return self._response("predict_log_proba")

    @property
    def decision_function(self):
        return self._response("decision_function")

    def transform(self, X):
        Xt = self._transform_prefix(X)
        final = self.steps[-1][1]
        return Xt if final in (None, "passthrough") else final.transform(Xt)

    def fit_transform(self, X, y=None):
        Xt = self._fit_transform_steps(X, y)
        final = self.steps[-1][1]
        return Xt if final in (None, "passthrough") else _fit_transform(final, Xt, y)

    def score(self, X, y=None):
        return self.steps[-1][1].score(self._transform_prefix(X), y)


class FeatureUnion(_Transformer):
    """Concatenate weighted branches, using CSR when any branch is sparse."""
    _params = ("transformer_list", "transformer_weights", "verbose_feature_names_out")
    verbose_feature_names_out = True

    def __init__(self, transformer_list, *, transformer_weights=None, verbose_feature_names_out=True):
        self.transformer_list = transformer_list
        self.transformer_weights = transformer_weights
        self.verbose_feature_names_out = verbose_feature_names_out

    def _active_branches(self):
        return ((name, trans) for name, trans in self.transformer_list if trans not in (None, "drop"))

    def _record_width(self, X):
        # A union of text or dictionary vectorizers may have no input width.
        self.__dict__.pop("n_features_in_", None)
        for _, trans in self._active_branches():
            if trans == "passthrough":
                self.n_features_in_ = _feature_block(X).shape[1]
                return
            if hasattr(trans, "n_features_in_"):
                self.n_features_in_ = trans.n_features_in_
                return

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Concatenate branch names, prefixing each with its branch by default."""
        blocks = []
        for name, trans in self._active_branches():
            if trans == "passthrough":
                if not hasattr(self, "n_features_in_"):
                    raise _not_fitted()
                out = _input_names(self.n_features_in_, input_features)
            else:
                out = _transform_names(name, trans, input_features)
            blocks.append((name, out))
        return _stack_names(blocks, bool(self.verbose_feature_names_out))

    def _weighted(self, name, arr):
        if self.transformer_weights and name in self.transformer_weights:
            return arr * self.transformer_weights[name]
        return arr

    def fit(self, X, y=None):
        for _, trans in self._active_branches():
            if trans != "passthrough":
                trans.fit(X, y)
        self._record_width(X)
        return self

    def _combine(self, X, apply):
        blocks = []
        for name, trans in self._active_branches():
            out = X if trans == "passthrough" else apply(trans)
            blocks.append(self._weighted(name, _feature_block(out)))
        rows = X.shape[0] if hasattr(X, "shape") else len(X)
        return _stack_blocks(blocks, rows)

    def transform(self, X):
        return self._combine(X, lambda trans: trans.transform(X))

    def fit_transform(self, X, y=None):
        result = self._combine(X, lambda trans: _fit_transform(trans, X, y))
        self._record_width(X)
        return result
