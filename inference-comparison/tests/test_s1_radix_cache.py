from sglang_replica.s1_radix_cache import RadixCache


def make_cache(num_slots: int = 64) -> RadixCache:
    """Return a small cache; KV contents don't matter for tree tests."""
    return RadixCache(num_slots, n_layer=1, n_head=1, d_head=1)


def test_partial_match_splits_the_edge():
    cache = make_cache()
    slots = cache.allocate(10)
    cache.insert(list(range(10)), slots)

    matched, node = cache.match_prefix([0, 1, 2, 3, 99])
    assert matched == slots[:4]
    assert node.tokens == (0, 1, 2, 3)
    assert cache.cached_tokens() == 10


def test_duplicate_insert_frees_only_the_duplicates():
    cache = make_cache()
    first = cache.allocate(6)
    cache.insert([1, 2, 3, 4, 5, 6], first)
    free_before = len(cache.free_slots)

    # Another request computed the same first four tokens itself, then diverged.
    second = cache.allocate(6)
    cache.insert([1, 2, 3, 4, 7, 8], second)
    assert len(cache.free_slots) == free_before - 6 + 4
    assert cache.match_prefix([1, 2, 3, 4, 7, 8])[0] == first[:4] + second[4:]


def test_eviction_is_lru_and_skips_locked():
    cache = make_cache(num_slots=12)
    for first_token in (10, 20, 30):
        cache.insert([first_token, 1, 2, 3], cache.allocate(4))
    _, oldest = cache.match_prefix([10, 1, 2, 3])
    cache.lock(oldest)
    cache.match_prefix([30, 1, 2, 3])  # 20 is now least recently used

    cache.allocate(4)
    assert cache.match_prefix([20, 1, 2, 3])[0] == []
    assert len(cache.match_prefix([10, 1, 2, 3])[0]) == 4
    assert len(cache.match_prefix([30, 1, 2, 3])[0]) == 4


def test_split_keeps_the_lock():
    cache = make_cache(num_slots=8)
    cache.insert([1, 2, 3, 4], cache.allocate(4))
    _, node = cache.match_prefix([1, 2, 3, 4])
    cache.lock(node)

    # Splits the locked edge after two tokens.
    cache.insert([1, 2, 9, 9], cache.allocate(4))
    cache.evict(8)
    assert len(cache.match_prefix([1, 2, 3, 4])[0]) == 4
    assert cache.match_prefix([1, 2, 9, 9])[0][2:] == []

    cache.unlock(node)
    cache.evict(8)
    assert cache.cached_tokens() == 0
