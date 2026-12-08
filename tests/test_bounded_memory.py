"""The memory bounds of a hierarchical search: HierarchicalSearch(max_inner_rows=...) and the
leaf banks' series_group. Both bound what a search holds, never what it finds, so each is
checked against the same search without the bound: the same peaks, and the same series
wherever a hook may read them."""
import numpy as np
import pytest

from matchedfilter import search as _search
from matchedfilter._hierarchical import HierarchicalFilter
from matchedfilter.search import HierarchicalSearch, Inner, Leaf, Root
from matchedfilter.time_domain import TimeDomainFilterBank

from test_hierarchical_search import (LEAF, N, VALID, _assert_same_peaks, _collect,
                                      _complex_taps, _inputs, _real_taps, _spec, BAND)


def _wide_tree(rng, n_inner=9, leaf_counts=(101, 151)):
    """A root with n_inner real inner filters (packed in pairs: (n_inner + 1) // 2 rows), each
    above one leaf group, and two groups that also have a leaf directly below the root."""
    groups = [Inner(_real_taps(rng, int(c)),
                    children=[Leaf(_complex_taps(rng, leaf_counts), leaf_counts,
                                   node_id=("leaf", i))], node_id=("inner", i))
              for i, c in enumerate(rng.integers(151, 601, n_inner))]
    direct = Leaf(_complex_taps(rng, (121,)), (121,), node_id=("direct", 0))
    return Root(_spec(rng), BAND, children=groups + [direct], node_id="root")


def _deep_tree(rng):
    """Root -> three inner filters -> two or three inner filters each -> leaves."""
    mids = []
    for i, c in enumerate((301, 401, 251)):
        kids = [Inner(_real_taps(rng, int(d)),
                      children=[Leaf(_complex_taps(rng, (101, 131)), (101, 131),
                                     node_id=("deep", i, j))])
                for j, d in enumerate((201, 251, 181)[: 2 + i % 2])]
        mids.append(Inner(_real_taps(rng, c), children=kids, node_id=("mid", i)))
    return Root(_spec(rng), BAND, children=mids, node_id="root4")


def _by_leaf(got):
    return {(g[0], g[1], g[2]): (g[3], g[4]) for g in got}


def _assert_same_search(free, bounded, pad, windows=None):
    a, b = _by_leaf(free), _by_leaf(bounded)
    assert a.keys() == b.keys()
    for key, (peaks, parent) in a.items():
        p2, s2 = b[key]
        _assert_same_peaks(p2, peaks)
        lo, hi = VALID[0] - pad, VALID[1] + pad
        np.testing.assert_allclose(s2[lo:hi], parent[lo:hi], rtol=0,
                                   atol=1e-6 * max(1.0, np.abs(parent).max()))


@pytest.mark.parametrize("rows", [1, 2, 3, 64])
def test_bounded_rows_find_what_the_unbounded_search_finds(rows):
    rng = np.random.default_rng(21)
    root = _wide_tree(rng)
    inputs = _inputs(rng)
    free = HierarchicalSearch([root], threshold=0.0, leaf_options=LEAF)
    want = _collect(free, inputs)
    _search._INNER_ROW_POOL.clear()
    bounded = HierarchicalSearch([root], threshold=0.0, leaf_options=LEAF, max_inner_rows=rows)
    got = _collect(bounded, inputs)
    assert len(got) == len(want) == 10 * 2 * 2       # leaves x chunks x channels
    _assert_same_search(want, got, free.pad(root))
    # the rows held are the pool's, at most `rows` per channel
    for (length, channel, depth), pool in _search._INNER_ROW_POOL.items():
        assert pool["slots"].shape[0] <= rows and depth == 0


@pytest.mark.parametrize("rows", [1, 2])
def test_bounded_rows_on_four_levels(rows):
    rng = np.random.default_rng(22)
    root = _deep_tree(rng)
    inputs = _inputs(rng, nblocks=1)
    free = HierarchicalSearch([root], threshold=0.0, leaf_options=LEAF)
    want = _collect(free, inputs)
    _search._INNER_ROW_POOL.clear()
    bounded = HierarchicalSearch([root], threshold=0.0, leaf_options=LEAF, max_inner_rows=rows)
    got = _collect(bounded, inputs)
    assert len(got) == len(want) == 7 * 2
    _assert_same_search(want, got, free.pad(root))
    # one pool per depth: a parent's rows are not reused while its children are produced
    assert {k[2] for k in _search._INNER_ROW_POOL} == {0, 1}


def test_bounded_searches_take_turns_in_one_pool():
    """Two searches, one after another, as pycbc runs one search per top template: each
    finds what it finds alone, and the second reuses the first's rows."""
    rng = np.random.default_rng(23)
    roots = [_wide_tree(rng, n_inner=7), _wide_tree(rng, n_inner=5)]
    inputs = _inputs(rng)
    want = [_collect(HierarchicalSearch([r], threshold=0.0, leaf_options=LEAF), inputs)
            for r in roots]
    _search._INNER_ROW_POOL.clear()
    got = []
    for r in roots:
        got.append(_collect(HierarchicalSearch([r], threshold=0.0, leaf_options=LEAF,
                                               max_inner_rows=2), inputs))
    pools = dict(_search._INNER_ROW_POOL)
    assert len(pools) == 2                           # (length, channel, depth 0) per channel
    for r, w, g in zip(roots, want, got):
        _assert_same_search(w, g, HierarchicalSearch([r], threshold=0.0,
                                                     leaf_options=LEAF).pad(r))


def test_reused_pool_rows_read_as_fresh():
    """A narrow window after a full chunk, through rows another group wrote: the parent reads
    as zero outside the span its leaf needs, as without a bound."""
    rng = np.random.default_rng(24)
    root = _wide_tree(rng, n_inner=6)
    inputs = _inputs(rng)
    narrow = [(12000, 14000)]

    def windows(leaf, chunk, ch, extra):
        if chunk == 0:
            return None
        if leaf.node_id == ("leaf", 3) and ch == "B":
            return [(a - extra, b + extra) for a, b in narrow]
        return []
    _search._INNER_ROW_POOL.clear()
    search = HierarchicalSearch([root], threshold=0.0, leaf_options=LEAF, context=300,
                                max_inner_rows=1)
    late = [g for g in _collect(search, inputs, windows=windows) if g[1] == 1]
    assert {(g[0], g[2]) for g in late} == {(("leaf", 3), "A"), (("leaf", 3), "B")}
    for node_id, k, ch, peaks, parent in late:
        if ch == "A":
            assert peaks.snr.size == 0 and not parent.any()
            continue
        leaf = root.children[3].children[0]
        pad = search.leaf_bank(root, leaf).max_block_length
        lo, hi = narrow[0][0] - 300 - pad, narrow[0][1] + 300 + pad
        assert parent[lo:hi].any()
        assert not parent[:lo].any() and not parent[hi:].any()


def test_max_inner_rows_must_be_positive():
    with pytest.raises(ValueError, match="max_inner_rows"):
        HierarchicalSearch([], threshold=6.0, max_inner_rows=0)


def test_a_series_group_bounds_buffers_and_keeps_the_peaks():
    """A gated leaf bank with series_group=4 (rather than the library's 32 or 64) finds the
    same peaks: the gate chain is priced at the default group either way, so the two banks
    choose the same chain and thresholds and differ only in how many blocks a call batches."""
    from test_complex_taps import _quadrature_bank
    rng = np.random.default_rng(25)
    counts = list(rng.integers(150, 401, 12))
    taps, w, df = _quadrature_bank(rng, counts)
    L = 1 << 17
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(L)) *
                     np.sqrt(np.interp(np.fft.rfftfreq(L, 1 / 2048.0), np.arange(w.size) * df, w)
                             + 1e-12)).astype(np.float32)
    zc = TimeDomainFilterBank(taps, tap_counts=counts, engine="corr").correlate_series(x)
    scale = 1.0 / np.sqrt(np.mean(np.abs(zc[:, 4096:-4096]) ** 2, axis=1) / 2)
    taps = taps * scale[:, None].astype(np.float32)
    for j, i in enumerate(range(0, len(counts), 3)):
        c = counts[i]
        pos = 15000 + j * (L - 30000) // 4
        x[pos:pos + c] += (9.0 / scale[i]) * np.real(taps[i, :c][::-1]) / np.linalg.norm(taps[i, :c]) * 3

    def run(series_group):
        bank = TimeDomainFilterBank(taps, tap_counts=counts, engine="hier", threshold=5.5,
                                    binsize=2048, series_group=series_group)
        bank.set_reference(w, delta_f=df)
        return bank, bank.filter_series(x)
    # A first bank on a fresh machine also times the cost model's calibration: built before
    # the two compared, it leaves them priced from the same costs.
    run(None)
    b0, want = run(None)
    b4, got = run(4)
    assert want.snr.size > 0, "the injections must trigger"
    assert [g.plan.config for g in b4._groups] == [g.plan.config for g in b0._groups]
    _assert_same_peaks(got, want, rtol=1e-5)


def test_series_group_is_checked():
    with pytest.raises(ValueError, match="series_group"):
        TimeDomainFilterBank(_complex_taps(np.random.default_rng(26), (51,)), (51,),
                             engine="hier", series_group=0)
    for bad in (0, 70000):
        with pytest.raises(ValueError, match="series_group"):
            HierarchicalFilter(1024, ntemplates=4, series_group=bad)


@pytest.mark.parametrize("slots", [1, 4, 32])
def test_full_slots_find_the_same_peaks(slots):
    """A gated leaf bank holding only `slots` full-band spectra, made from the taps when a
    survivor is refined, finds exactly the peaks of one holding every spectrum."""
    from test_complex_taps import _quadrature_bank
    rng = np.random.default_rng(27)
    counts = list(rng.integers(150, 401, 12))
    taps, w, df = _quadrature_bank(rng, counts)
    L = 1 << 17
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(L)) *
                     np.sqrt(np.interp(np.fft.rfftfreq(L, 1 / 2048.0), np.arange(w.size) * df, w)
                             + 1e-12)).astype(np.float32)
    zc = TimeDomainFilterBank(taps, tap_counts=counts, engine="corr").correlate_series(x)
    scale = 1.0 / np.sqrt(np.mean(np.abs(zc[:, 4096:-4096]) ** 2, axis=1) / 2)
    taps = taps * scale[:, None].astype(np.float32)
    for j, i in enumerate(range(0, len(counts), 2)):
        c = counts[i]
        pos = 12000 + j * (L - 24000) // 6
        x[pos:pos + c] += (9.0 / scale[i]) * np.real(taps[i, :c][::-1]) / np.linalg.norm(taps[i, :c]) * 3

    def run(full_slots):
        bank = TimeDomainFilterBank(taps, tap_counts=counts, engine="hier", threshold=5.5,
                                    binsize=2048, full_slots=full_slots)
        bank.set_reference(w, delta_f=df)
        return bank, bank.filter_series(x)
    run(None)
    b0, want = run(None)
    bs, got = run(slots)
    assert want.snr.size > 0, "the injections must trigger"
    assert [g.plan.config for g in bs._groups] == [g.plan.config for g in b0._groups]
    _assert_same_peaks(got, want, rtol=1e-6)


def test_full_slots_is_checked():
    with pytest.raises(ValueError, match="full_slots"):
        TimeDomainFilterBank(_complex_taps(np.random.default_rng(28), (51,)), (51,),
                             engine="hier", full_slots=0)


def test_shared_transform_plans_find_the_same_peaks():
    """Gated leaf banks built while transform plans are shared find exactly the peaks of
    banks with plans of their own, and do share plans."""
    import matchedfilter as mf
    from test_complex_taps import _quadrature_bank
    rng = np.random.default_rng(29)
    counts = list(rng.integers(150, 401, 10))
    taps, w, df = _quadrature_bank(rng, counts)
    L = 1 << 17
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(L)) *
                     np.sqrt(np.interp(np.fft.rfftfreq(L, 1 / 2048.0), np.arange(w.size) * df, w)
                             + 1e-12)).astype(np.float32)
    zc = TimeDomainFilterBank(taps, tap_counts=counts, engine="corr").correlate_series(x)
    scale = 1.0 / np.sqrt(np.mean(np.abs(zc[:, 4096:-4096]) ** 2, axis=1) / 2)
    taps = taps * scale[:, None].astype(np.float32)
    for j, i in enumerate(range(0, len(counts), 2)):
        c = counts[i]
        pos = 12000 + j * (L - 24000) // 6
        x[pos:pos + c] += (9.0 / scale[i]) * np.real(taps[i, :c][::-1]) / np.linalg.norm(taps[i, :c]) * 3

    def run(sub):
        bank = TimeDomainFilterBank(taps[sub], tap_counts=[counts[i] for i in sub], engine="hier",
                                    threshold=5.5, binsize=2048)
        bank.set_reference(w, delta_f=df)
        return bank, bank.filter_series(x)
    halves = (list(range(0, 10, 2)), list(range(1, 10, 2)))
    run(halves[0])
    want = [run(h)[1] for h in halves]
    mf.set_plan_sharing(True)
    try:
        held = [run(h) for h in halves]           # both banks alive, sharing plans
        assert mf.plan_sharing()[1] > 0
        for (bank, got), w_ in zip(held, want):
            _assert_same_peaks(got, w_, rtol=1e-6)
    finally:
        mf.set_plan_sharing(False)


def test_shared_full_rows_find_the_same_peaks():
    """Gated leaf banks with full slots built while plans are shared use one set of full-band
    rows between them, and still find exactly the peaks of banks with rows of their own,
    also when they take turns (each refine reloads what another bank left there)."""
    import matchedfilter as mf
    from test_complex_taps import _quadrature_bank
    rng = np.random.default_rng(31)
    counts = list(rng.integers(150, 401, 10))
    taps, w, df = _quadrature_bank(rng, counts)
    L = 1 << 17
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(L)) *
                     np.sqrt(np.interp(np.fft.rfftfreq(L, 1 / 2048.0), np.arange(w.size) * df, w)
                             + 1e-12)).astype(np.float32)
    zc = TimeDomainFilterBank(taps, tap_counts=counts, engine="corr").correlate_series(x)
    scale = 1.0 / np.sqrt(np.mean(np.abs(zc[:, 4096:-4096]) ** 2, axis=1) / 2)
    taps = taps * scale[:, None].astype(np.float32)
    for j, i in enumerate(range(0, len(counts), 2)):
        c = counts[i]
        pos = 12000 + j * (L - 24000) // 6
        x[pos:pos + c] += (9.0 / scale[i]) * np.real(taps[i, :c][::-1]) / np.linalg.norm(taps[i, :c]) * 3
    y = x[::-1].copy()

    def build(sub):
        bank = TimeDomainFilterBank(taps[sub], tap_counts=[counts[i] for i in sub], engine="hier",
                                    threshold=5.5, binsize=2048, full_slots=4)
        bank.set_reference(w, delta_f=df)
        return bank
    parts = (list(range(0, 10, 2)), list(range(1, 10, 2)), list(range(0, 10, 3)))
    build(parts[0]).filter_series(x)
    want = [(b.filter_series(x), b.filter_series(y)) for b in (build(p) for p in parts)]
    mf.set_plan_sharing(True)
    try:
        banks = [build(p) for p in parts]          # all alive, sharing one set of rows
        assert mf.shared_full_plans() >= 1
        got_x = [b.filter_series(x) for b in banks]
        got_y = [b.filter_series(y) for b in banks[::-1]][::-1]   # the other order
        again = banks[0].filter_series(x)
        for (wx, wy), gx, gy in zip(want, got_x, got_y):
            assert wx.snr.size > 0, "the injections must trigger"
            _assert_same_peaks(gx, wx, rtol=1e-6)
            _assert_same_peaks(gy, wy, rtol=1e-6)
        _assert_same_peaks(again, want[0][0], rtol=1e-6)
        del banks, got_x, got_y, again
        import gc; gc.collect()
        assert mf.shared_full_plans() == 0
    finally:
        mf.set_plan_sharing(False)
