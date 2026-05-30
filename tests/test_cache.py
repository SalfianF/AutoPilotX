"""Tests for cache system."""
import pytest
import time
from autopilotx.optim.cache import LRUCache, compute_cache_key


def test_cache_basic():
    cache = LRUCache(max_size=10, default_ttl=60)
    cache.put("key1", "value1")
    assert cache.get("key1") == "value1"


def test_cache_lru_eviction():
    cache = LRUCache(max_size=3)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)
    cache.put("d", 4)  # Should evict "a"
    assert cache.get("a") is None
    assert cache.get("d") == 4


def test_cache_ttl():
    cache = LRUCache(max_size=10, default_ttl=1)
    cache.put("key", "value")
    assert cache.get("key") == "value"
    time.sleep(1.1)
    assert cache.get("key") is None


def test_cache_key():
    key1 = compute_cache_key({"input": "test"}, "model-1")
    key2 = compute_cache_key({"input": "test"}, "model-1")
    key3 = compute_cache_key({"input": "other"}, "model-1")
    assert key1 == key2
    assert key1 != key3
