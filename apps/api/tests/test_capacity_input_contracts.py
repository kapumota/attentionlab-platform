import pytest

from attentionlab_core import CapacityQuery, UnsupportedConfigError, spec_from_hf_config


@pytest.mark.parametrize("field", ["weight_dtype", "kv_dtype"])
def test_invalid_dtype_has_a_domain_error(field):
    with pytest.raises(ValueError, match="no soportado"):
        CapacityQuery(context_length=16, **{field: []}).validate()


def test_missing_layer_count_has_a_domain_error():
    with pytest.raises(UnsupportedConfigError):
        spec_from_hf_config({"model_type": "llama", "num_hidden_layers": None,
                             "first_k_dense_replace": 1})
