# Copyright © UChicago Argonne LLC
# See LICENSE file for details
import numpy as np

from pysimplemask.core.probes import find_shadow_edge, radial_profile


def _pattern(shape=(120, 140), center=(55.3, 71.6), stop=9):
    yy, xx = np.indices(shape)
    r = np.hypot(yy - center[0], xx - center[1])
    image = 1000.0 / (1.0 + (r / 10.0) ** 2)
    image[r < stop] = 0.0
    return image, r


def test_radial_profile_is_the_mean_of_each_ring():
    image, r = _pattern()
    mean, counts = radial_profile(image, None, (55.3, 71.6), max_radius=40)
    assert mean.shape == counts.shape == (40,)
    for ring in (0, 5, 12, 30):
        inside = (r >= ring) & (r < ring + 1)
        assert counts[ring] == inside.sum()
        assert np.isclose(mean[ring], image[inside].mean())


def test_radial_profile_leaves_out_masked_and_flagged_pixels():
    image, r = _pattern()
    image[40, 60] = -1.0                 # a flag of the detector, not an intensity
    image[41, 60] = np.nan
    mask = np.ones(image.shape, dtype=bool)
    mask[:, :60] = False
    mean, counts = radial_profile(image, mask, (55.3, 71.6), max_radius=30)
    use = mask & np.isfinite(image) & (image >= 0)
    ring = 20
    inside = use & (r >= ring) & (r < ring + 1)
    assert counts[ring] == inside.sum()
    assert np.isclose(mean[ring], image[inside].mean())


def test_radial_profile_has_nan_where_a_ring_is_empty():
    image, _ = _pattern()
    mean, counts = radial_profile(image, np.zeros(image.shape, dtype=bool), (55.3, 71.6), 20)
    assert np.isnan(mean).all() and not counts.any()


def test_radial_profile_about_a_center_off_the_image():
    image, _ = _pattern()
    mean, counts = radial_profile(image, None, (-500.0, -500.0), max_radius=30)
    assert np.isnan(mean).all() and not counts.any()
    mean, counts = radial_profile(image, None, (-5.0, 10.0), max_radius=30)
    assert counts[:5].sum() == 0 and counts[10:].sum() > 0


def test_shadow_edge_is_where_the_profile_rises():
    image, _ = _pattern(stop=9)
    mean, _ = radial_profile(image, None, (55.3, 71.6), max_radius=40)
    peak, edge = find_shadow_edge(mean)
    assert 8 <= edge <= 10 and edge <= peak <= 11


def test_shadow_edge_of_nothing_is_none():
    assert find_shadow_edge(np.zeros(10)) == (None, None)
    assert find_shadow_edge(np.full(10, np.nan)) == (None, None)
    assert find_shadow_edge(np.array([])) == (None, None)


def test_region_stats_of_the_kept_pixels():
    from pysimplemask.core.probes import region_stats

    image = np.arange(60, dtype=float).reshape(6, 10)
    image[2, 3] = 500.0
    image[3, 4] = np.nan
    mask = np.ones(image.shape, dtype=bool)
    mask[2, 5] = False
    stats = region_stats(image, mask, (1, 5, 2, 8), brightest=2)
    values = image[1:5, 2:8][mask[1:5, 2:8] & np.isfinite(image[1:5, 2:8])]
    assert stats["pixels"] == 24 and stats["masked_pixels"] == 2
    assert stats["max"] == 500.0 and np.isclose(stats["mean"], values.mean())
    assert np.isclose(stats["median"], np.median(values))
    assert stats["brightest"][0] == (2, 3, 500.0) and len(stats["brightest"]) == 2
    assert stats["zeros"] == 0 and stats["negative"] == 0


def test_region_stats_of_nothing():
    from pysimplemask.core.probes import region_stats

    image = np.ones((4, 4))
    stats = region_stats(image, np.zeros((4, 4), dtype=bool), (0, 4, 0, 4))
    assert stats["pixels"] == 16 and stats["masked_pixels"] == 16
    assert stats["mean"] is None and stats["brightest"] == []


def test_map_profile_is_the_mean_in_each_bin():
    from pysimplemask.core.probes import map_profile

    xmap = np.tile(np.linspace(0.0, 1.0, 50), (20, 1))
    image = 10.0 * xmap + 1.0
    centers, mean, counts = map_profile(image, None, xmap, num=5)
    assert np.allclose(centers, [0.1, 0.3, 0.5, 0.7, 0.9])
    assert counts.sum() == image.size and (counts == 200).all()
    # 50 columns in 5 bins: the mean of a bin is near the value at its middle
    assert np.allclose(mean, 10.0 * centers + 1.0, atol=0.15)

    mask = xmap < 0.5
    centers, mean, counts = map_profile(image, mask, xmap, num=5, low=0.0, high=1.0)
    assert counts[3:].sum() == 0 and np.isnan(mean[3:]).all() and np.isfinite(mean[:2]).all()


def test_map_profile_of_nothing_is_empty():
    from pysimplemask.core.probes import map_profile

    xmap = np.ones((4, 4))
    for args in ((np.zeros((4, 4), dtype=bool),), (None,)):
        centers, mean, counts = map_profile(np.ones((4, 4)), args[0], xmap, num=5)
        assert len(centers) == len(mean) == len(counts) == 0
