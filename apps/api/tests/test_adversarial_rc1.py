import pytest
from fastapi.testclient import TestClient
from app.main import create_app
from app.core.catalog import catalog_entry, catalog_spec
from app.core.capacity import CapacityQuery, plan, max_context

client = TestClient(create_app())
@pytest.mark.parametrize('key,value',[('num_hidden_layers',0),('num_hidden_layers',-1),('num_hidden_layers',513),('hidden_size','abc'),('hidden_size',-1),('head_dim',-128),('head_dim',1.5),('num_key_value_heads',0),('num_attention_heads',False),('layer_types',['mamba']*32),('layer_types',['full_attention']),('max_position_embeddings',-1),('tie_word_embeddings','false'),('sliding_window',0),('mlp_bias',True)])
def test_invalid_configs(key,value):
    config = dict(catalog_entry('llama-3.1-8b')['config'], **{key:value})
    r = client.post('/api/capacity/plan',json={'hf_config':config})
    assert r.status_code == 422, r.text

def test_context_limit():
    s=catalog_spec('qwen2.5-0.5b')
    r=plan(s,CapacityQuery(context_length=32769,weight_dtype='int4_g128'))
    assert not r.fits and r.memory_fits and r.status=='UNSUPPORTED_CONFIGURATION'
    assert r.max_context_at_concurrency==32768 and r.max_context_memory_only>32768 and r.max_concurrency_at_context==0

def test_memory_search_non_power_of_two_upper():
    s=catalog_spec('qwen2.5-0.5b')
    assert max_context(s,CapacityQuery(context_length=1),upper=37)==37

def test_public_health_and_catalog():
    assert client.get('/api/health').status_code==200
    assert len(client.get('/api/capacity/catalog').json()['models'])==11
