from app.core.ttl_cache import TTLCache


def test_returns_a_value_until_it_expires():
    now = [100.0]
    cache = TTLCache(clock=lambda: now[0])
    cache.set("k", "v", ttl_seconds=10)
    assert cache.get("k") == "v"
    now[0] = 109.9
    assert cache.get("k") == "v"
    now[0] = 110.0
    assert cache.get("k") is None and len(cache) == 0


def test_zero_ttl_stores_nothing():
    cache = TTLCache()
    cache.set("k", "v", ttl_seconds=0)
    assert cache.get("k") is None


def test_evicts_the_least_recently_used_entry():
    cache = TTLCache(max_entries=2)
    cache.set("a", 1, 60)
    cache.set("b", 2, 60)
    cache.get("a")  # a is now the most recent
    cache.set("c", 3, 60)
    assert cache.get("b") is None
    assert cache.get("a") == 1 and cache.get("c") == 3
