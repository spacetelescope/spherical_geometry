import os
import os.path
import math
import random

import numpy as np
import pytest
from numpy.testing import assert_almost_equal, assert_allclose

from spherical_geometry import graph, great_circle_arc, polygon, vector
from spherical_geometry.tests.helpers import (
    ROOT_DIR,
    get_point_set,
    resolve_imagename
)

try:
    from spherical_geometry import math_util
except ImportError:
    math_util = None

graph.DEBUG = True


def test_normalize_vector():
    x, y, z = np.ogrid[-100:100:11,-100:100:11,-100:100:11]
    xyz = np.dstack((x.flatten(), y.flatten(), z.flatten()))[0]
    xyzn = vector.normalize_vector(xyz)
    l = np.sqrt(np.sum(xyzn * xyzn, axis=-1))
    assert_almost_equal(l, 1.0)


def test_normalize_unit_vector():
    for i in range(3):
        xyz = [0.0, 0.0, 0.0]
        xyz[i] = 1.0
        xyzn = vector.normalize_vector(xyz)
        l = np.sqrt(np.sum(xyzn * xyzn, axis=-1))
        assert_almost_equal(l, 1.0)


def test_lonlat_to_vector():
    npx, npy, npz = vector.lonlat_to_vector(np.arange(-360, 360, 1), 90)
    assert_almost_equal(npx, 0.0)
    assert_almost_equal(npy, 0.0)
    assert_almost_equal(npz, 1.0)

    spx, spy, spz = vector.lonlat_to_vector(np.arange(-360, 360, 1), -90)
    assert_almost_equal(spx, 0.0)
    assert_almost_equal(spy, 0.0)
    assert_almost_equal(spz, -1.0)

    eqx, eqy, eqz = vector.lonlat_to_vector(np.arange(-360, 360, 1), 0)
    assert_almost_equal(eqz, 0.0)


def test_vector_to_lonlat():
    lon, lat = vector.vector_to_lonlat(0, 0, 1)
    assert_almost_equal(lat, 90)

    lon, lat = vector.vector_to_lonlat(0, 0, -1)
    assert_almost_equal(lat, -90)

    lon, lat = vector.vector_to_lonlat(1, 1, 0)
    assert_almost_equal(lon, 45.0)
    assert_almost_equal(lat, 0.0)

    lon, lat = vector.vector_to_lonlat(1, -1, 0)
    assert_almost_equal(lon, 315.0)
    assert_almost_equal(lat, 0.0)


def test_radec_to_vector():
    npx, npy, npz = vector.radec_to_vector(np.arange(-360, 360, 1), 90)
    assert_almost_equal(npx, 0.0)
    assert_almost_equal(npy, 0.0)
    assert_almost_equal(npz, 1.0)

    spx, spy, spz = vector.radec_to_vector(np.arange(-360, 360, 1), -90)
    assert_almost_equal(spx, 0.0)
    assert_almost_equal(spy, 0.0)
    assert_almost_equal(spz, -1.0)

    eqx, eqy, eqz = vector.radec_to_vector(np.arange(-360, 360, 1), 0)
    assert_almost_equal(eqz, 0.0)


def test_vector_to_radec():
    lon, lat = vector.vector_to_radec(0, 0, 1)
    assert_almost_equal(lat, 90)

    lon, lat = vector.vector_to_radec(0, 0, -1)
    assert_almost_equal(lat, -90)

    lon, lat = vector.vector_to_radec(1, 1, 0)
    assert_almost_equal(lon, 45.0)
    assert_almost_equal(lat, 0.0)

    lon, lat = vector.vector_to_radec(1, -1, 0)
    assert_almost_equal(lon, 315.0)
    assert_almost_equal(lat, 0.0)


def test_is_clockwise():
    clockwise_poly = polygon.SphericalPolygon.from_cone(0.0, 90.0, 1.0)
    assert clockwise_poly.is_clockwise()

    points = list(clockwise_poly.points)[0]
    inside = list(clockwise_poly.inside)[0]
    outside = -1.0 * inside

    rpoints = points[::-1]
    reverse_poly = polygon.SphericalPolygon(rpoints, inside=inside)
    assert reverse_poly.is_clockwise()

    complement_poly = polygon.SphericalPolygon(points, inside=outside)
    assert not complement_poly.is_clockwise()


def test_midpoint():
    avec = [(float(i+7), float(j+7))
            for i in range(0, 11, 5)
            for j in range(0, 11, 5)]

    bvec = [(float(i+10), float(j+10))
            for i in range(0, 11, 5)
            for j in range(0, 11, 5)]

    for a in avec:
        A = np.asarray(vector.lonlat_to_vector(a[0], a[1]))
        for b in bvec:
            B = np.asarray(vector.lonlat_to_vector(b[0], b[1]))
            C = great_circle_arc.midpoint(A, B)
            aclen = great_circle_arc.length(A, C)
            bclen = great_circle_arc.length(B, C)
            assert abs(aclen - bclen) < 1.0e-10


def test_intersects_point():
    A = np.asarray(vector.lonlat_to_vector(60.0, 0.0))
    B = np.asarray(vector.lonlat_to_vector(60.0, 30.0))
    for i in range(1, 29):
        C = vector.lonlat_to_vector(60.0, float(i))
        assert great_circle_arc.intersects_point(A, B, C)

    A = vector.lonlat_to_vector(0.0, 60.0)
    B = vector.lonlat_to_vector(30.0, 60.0)
    for i in range(1, 29):
        C = vector.lonlat_to_vector(float(i), 60.0)
        assert not great_circle_arc.intersects_point(A, B, C)


def test_interpolate():
    A = np.asarray(vector.lonlat_to_vector(60.0, 0.0))
    B = np.asarray(vector.lonlat_to_vector(60.0, 30.0))
    cvec = great_circle_arc.interpolate(A, B, steps=10)

    first_length = great_circle_arc.length(cvec[0], cvec[1])
    for i in range(1, 9):
        length = great_circle_arc.length(cvec[i], cvec[i+1])
        assert abs(length - first_length) < 1.0e-10


def test_overlap():
    y_eps = 1e-8

    def build_polygon(offset):
        points = []
        corners = [(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0)]
        for corner in corners:
            x, y = corner
            points.append(
                np.asarray(vector.lonlat_to_vector(x + offset, y + y_eps))
            )
        poly = polygon.SphericalPolygon(points)
        return poly

    first_poly = build_polygon(0.0)
    for i in range(11):
        offset = float(i)
        second_poly = build_polygon(offset)
        overlap_area = first_poly.overlap(second_poly)
        calculated_area = (10.0 - offset) / 10.0
        assert abs(overlap_area - calculated_area) < 0.0005


def test_from_wcs_fits_header():
    from astropy.io import fits

    filename = os.path.join(ROOT_DIR, 'j8bt06nyq_flt.fits')
    header = fits.getheader(filename, ext=('SCI', 1))

    poly = polygon.SphericalPolygon.from_wcs(header)
    for lonlat in poly.to_lonlat():
        lonlat = np.array(lonlat).T
        assert_allclose(
            lonlat,
            np.repeat([(6.027148333333, -72.08351111111)], repeats=lonlat.shape[0], axis=0),
            atol=0.2,
        )


@pytest.mark.parametrize(
    "test_point,rotation,reference_vertices",
    [
        (
            (0.88955854, 87.53857137),
            32,
            np.array(
                [
                    [0.44159697, 87.45224248],
                    [358.86610698, 87.55693661],
                    [1.36978903, 87.62469705],
                    [2.88036391, 87.51714578],
                    [0.44159697, 87.45224248],
                ]
            ),
        ),
        (
            (20.6543883, 87.60498618),
            32,
            np.array(
                [
                    [20.19444467, 87.51865521],
                    [18.57443849, 87.62330885],
                    [21.14842456, 87.69110946],
                    [22.69986438, 87.5835194],
                    [20.19444467, 87.51865521],
                ]
            ),
        ),
        (
            (343.19474696, 85.05565535),
            32,
            np.array(
                [
                    [342.96766232, 84.96936492],
                    [342.19027446, 85.07478896],
                    [343.4297577, 85.1418237],
                    [344.19107242, 85.0349796],
                    [342.96766232, 84.96936492],
                ]
            ),
        ),
        (
            (8.94286202, 85.50465173),
            32,
            np.array(
                [
                    [8.69357802, 85.41835743],
                    [7.83787748, 85.52370944],
                    [9.2017496, 85.59081592],
                    [10.0380017, 85.48390137],
                    [8.69357802, 85.41835743],
                ]
            ),
        ),
        (
            (27.38417684, 85.03404907),
            32,
            np.array(
                [
                    [27.15806084, 84.94775881],
                    [26.38408053, 85.05318598],
                    [27.61814952, 85.1202176],
                    [28.37619642, 85.01337658],
                    [27.15806084, 84.94775881],
                ]
            ),
        ),
        (
            (310.53503934, 88.56749324),
            32,
            np.array(
                [
                    [309.78378196, 88.48111162],
                    [307.04133564, 88.58475081],
                    [311.38208432, 88.65355518],
                    [313.93283528, 88.54500777],
                    [309.78378196, 88.48111162],
                ]
            ),
        ),
        (
            (0, 60),
            32,
            np.array(
                [
                    [3.59960278e02, 5.99137429e01],
                    [3.59827427e02, 6.00197743e01],
                    [3.99098728e-02, 6.00862030e01],
                    [1.72346200e-01, 5.99799589e01],
                    [3.59960278e02, 5.99137429e01],
                ]
            ),
        ),
        (
            (0, 90),
            32,
            np.array(
                [
                    [347.0, 89.91148012],
                    [257.01398823, 89.91150173],
                    [167.0, 89.91152333],
                    [76.98601177, 89.91150173],
                    [347.0, 89.91148012],
                ]
            ),
        ),
        (
            (12, 66),
            32,
            np.array(
                [
                    [11.95120786, 65.91374114],
                    [11.78781877, 66.01974085],
                    [12.04909914, 66.08620122],
                    [12.21182644, 65.97992557],
                    [11.95120786, 65.91374114],
                ]
            ),
        ),
    ],
)
def test_from_wcs_gwcs(test_point, rotation, reference_vertices):
    import astropy.coordinates as coord
    import astropy.modeling.models as amm
    import astropy.units as u
    from gwcs import WCS, coordinate_frames

    bounding_box = ((-0.5, 4096 - 0.5), (-0.5, 4096 - 0.5))

    transform = (amm.Shift(-2048) & amm.Shift(-2048)) | (
        amm.Scale(0.11 / 3600.0) & amm.Scale(0.11 / 3600.0)
        | amm.Rotation2D(rotation)
        | amm.Pix2Sky_TAN()
        | amm.RotateNative2Celestial(*test_point, 180.0)
    )
    detector_frame = coordinate_frames.Frame2D(
        name="detector", axes_names=("x", "y"), unit=(u.pix, u.pix)
    )
    sky_frame = coordinate_frames.CelestialFrame(
        reference_frame=coord.ICRS(), name="icrs", unit=(u.deg, u.deg)
    )
    wcsobj = WCS([(detector_frame, transform), (sky_frame, None)])
    wcsobj.bounding_box = bounding_box

    poly = polygon.SphericalPolygon.from_wcs(wcsobj)

    assert poly.area() > 0
    assert poly.contains_point(vector.lonlat_to_vector(*test_point))
    assert_allclose(np.stack(list(poly.to_lonlat())[0], axis=1), reference_vertices)


def test_intersects_poly_simple():
    lon1 = [-10, 10, 10, -10, -10]
    lat1 = [30, 30, 0, 0, 30]
    poly1 = polygon.SphericalPolygon.from_lonlat(lon1, lat1)

    ra2 = [-5, 15, 15, -5, -5]
    dec2 = [20, 20, -10, -10, 20]
    poly2 = polygon.SphericalPolygon.from_radec(ra2, dec2)

    assert poly1.intersects_poly(poly2)

    # Make sure it isn't order-dependent
    lon1 = lon1[::-1]
    lat1 = lat1[::-1]
    poly1 = polygon.SphericalPolygon.from_lonlat(lon1, lat1)

    ra2 = ra2[::-1]
    dec2 = dec2[::-1]
    poly2 = polygon.SphericalPolygon.from_radec(ra2, dec2)

    assert poly1.intersects_poly(poly2)


def test_intersects_poly_fully_contained():
    lon1 = [-10, 10, 10, -10, -10]
    lat1 = [30, 30, 0, 0, 30]
    poly1 = polygon.SphericalPolygon.from_lonlat(lon1, lat1)

    lon2 = [-5, 5, 5, -5, -5]
    lat2 = [20, 20, 10, 10, 20]
    poly2 = polygon.SphericalPolygon.from_lonlat(lon2, lat2)

    assert poly1.intersects_poly(poly2)

    # Make sure it isn't order-dependent
    lon1 = lon1[::-1]
    lat1 = lat1[::-1]
    poly1 = polygon.SphericalPolygon.from_lonlat(lon1, lat1)

    lon2 = lon2[::-1]
    lat2 = lat2[::-1]
    poly2 = polygon.SphericalPolygon.from_lonlat(lon2, lat2)

    assert poly1.intersects_poly(poly2)


def test_hard_intersects_poly():
    lon1 = [-10, 10, 10, -10, -10]
    lat1 = [30, 30, 0, 0, 30]
    poly1 = polygon.SphericalPolygon.from_lonlat(lon1, lat1)

    lon2 = [-20, 20, 20, -20, -20]
    lat2 = [20, 20, 10, 10, 20]
    poly2 = polygon.SphericalPolygon.from_lonlat(lon2, lat2)

    assert poly1.intersects_poly(poly2)

    # Make sure it isn't order-dependent
    lon1 = lon1[::-1]
    lat1 = lat1[::-1]
    poly1 = polygon.SphericalPolygon.from_lonlat(lon1, lat1)

    lon2 = lon2[::-1]
    lat2 = lat2[::-1]
    poly2 = polygon.SphericalPolygon.from_lonlat(lon2, lat2)

    assert poly1.intersects_poly(poly2)


def test_not_intersects_poly():
    lon1 = [-10, 10, 10, -10, -10]
    lat1 = [30, 30, 5, 5, 30]
    poly1 = polygon.SphericalPolygon.from_lonlat(lon1, lat1)

    lon2 = [-20, 20, 20, -20, -20]
    lat2 = [-20, -20, -10, -10, -20]
    poly2 = polygon.SphericalPolygon.from_lonlat(lon2, lat2)

    assert not poly1.intersects_poly(poly2)

    # Make sure it isn't order-dependent
    lon1 = lon1[::-1]
    lat1 = lat1[::-1]
    poly1 = polygon.SphericalPolygon.from_lonlat(lon1, lat1)

    lon2 = lon2[::-1]
    lat2 = lat2[::-1]
    poly2 = polygon.SphericalPolygon.from_lonlat(lon2, lat2)

    assert not poly1.intersects_poly(poly2)


def test_point_in_poly():
    point = np.asarray([-0.27475449, 0.47588873, -0.83548781])
    points = np.asarray([[ 0.04821217, -0.29877206, 0.95310589],
                         [ 0.04451801, -0.47274119, 0.88007608],
                         [-0.14916503, -0.46369786, 0.87334649],
                         [-0.16101648, -0.29210164, 0.94273555],
                         [ 0.04821217, -0.29877206, 0.95310589]])
    inside = np.asarray([-0.03416009, -0.36858623, 0.9289657])
    poly = polygon.SphericalPolygon(points, inside)
    assert not poly.contains_point(point)

    lon, lat = vector.vector_to_lonlat(point[0], point[1], point[2])
    assert not poly.contains_lonlat(lon, lat)


def test_point_in_poly_lots():
    from astropy import wcs as pywcs
    from astropy.io import fits

    header = fits.getheader(resolve_imagename(ROOT_DIR, "1904-77_TAN.fits"), ext=0)

    wcsobj1 = pywcs.WCS(header)
    wcsobj1.wcs.crval = [0, 87]
    wcsobj2 = pywcs.WCS(header)
    wcsobj2.wcs.crval = [20, 89]
    wcsobj3 = pywcs.WCS(header)
    wcsobj3.wcs.crval = [180, 89]

    poly1 = polygon.SphericalPolygon.from_wcs(wcsobj1, 1)
    poly2 = polygon.SphericalPolygon.from_wcs(wcsobj2, 1)
    poly3 = polygon.SphericalPolygon.from_wcs(wcsobj3, 1)

    points = get_point_set()
    count = 0
    for point in points:
        if (
            poly1.contains_point(point)
            or poly2.contains_point(point)
            or poly3.contains_point(point)
        ):
            count += 1

    assert count == 5
    assert poly1.intersects_poly(poly2)
    assert not poly1.intersects_poly(poly3)
    assert not poly2.intersects_poly(poly3)


def test_great_circle_arc_intersection():
    A = [-10, -10]
    B = [10, 10]

    C = [-25, 10]
    D = [15, -10]

    E = [-20, 40]
    F = [20, 40]

    correct = [0.99912414, -0.02936109, -0.02981403]

    A = vector.lonlat_to_vector(*A)
    B = vector.lonlat_to_vector(*B)
    C = vector.lonlat_to_vector(*C)
    D = vector.lonlat_to_vector(*D)
    E = vector.lonlat_to_vector(*E)
    F = vector.lonlat_to_vector(*F)

    assert great_circle_arc.intersects(A, B, C, D)
    r = great_circle_arc.intersection(A, B, C, D)
    assert r.shape == (3,)
    assert_almost_equal(r, correct)

    assert np.all(great_circle_arc.intersects([A], [B], [C], [D]))
    r = great_circle_arc.intersection([A], [B], [C], [D])
    assert r.shape == (1, 3)
    assert_almost_equal(r, [correct])

    assert np.all(great_circle_arc.intersects([A], [B], C, D))
    r = great_circle_arc.intersection([A], [B], C, D)
    assert r.shape == (1, 3)
    assert_almost_equal(r, [correct])

    assert not np.all(great_circle_arc.intersects([A, E], [B, F], [C], [D]))
    r = great_circle_arc.intersection([A, E], [B, F], [C], [D])
    assert r.shape == (2, 3)
    assert_almost_equal(r[0], correct)
    assert np.all(np.isnan(r[1]))

    # Test parallel arcs
    r = great_circle_arc.intersection(A, B, A, B)
    assert np.all(np.isnan(r))


def test_great_circle_arc_length():
    A = [90, 0]
    B = [-90, 0]
    A = vector.lonlat_to_vector(*A)
    B = vector.lonlat_to_vector(*B)
    assert_almost_equal(great_circle_arc.length(A, B), np.pi)

    A = [135, 0]
    B = [-90, 0]
    A = vector.lonlat_to_vector(*A)
    B = vector.lonlat_to_vector(*B)
    assert_almost_equal(great_circle_arc.length(A, B), (3.0 / 4.0) * np.pi)

    A = [0, 0]
    B = [0, 90]
    A = vector.lonlat_to_vector(*A)
    B = vector.lonlat_to_vector(*B)
    assert_almost_equal(great_circle_arc.length(A, B), np.pi / 2.0)


def test_great_circle_arc_angle():
    A = [1, 0, 0]
    B = [0, 1, 0]
    C = [0, 0, 1]
    assert great_circle_arc.angle(A, B, C) == (3.0 / 2.0) * np.pi

    # TODO: More angle tests


def test_cone():
    random.seed(0)
    for i in range(50):
        lon = random.randrange(-180, 180)
        lat = random.randrange(20, 90)
        _ = polygon.SphericalPolygon.from_cone(lon, lat, 8, steps=64)


def test_area():
    triangles = [
        ([[90, 0], [0, 45], [0, -45], [90, 0]], np.pi * 0.5),
        ([[90, 0], [0, 22.5], [0, -22.5], [90, 0]], np.pi * 0.25),
        ([[90, 0], [0, 11.25], [0, -11.25], [90, 0]], np.pi * 0.125)
        ]

    for tri, area in triangles:
        tri = np.array(tri)
        x, y, z = vector.lonlat_to_vector(tri[:, 1], tri[:, 0])
        points = np.dstack((x, y, z))[0]
        poly = polygon.SphericalPolygon(points)
        calc_area = poly.area()
        assert_almost_equal(calc_area, area)


def test_cone_area():
    saved_area = None
    for lon in (0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330):
        for lat in (0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330):
            area = polygon.SphericalPolygon.from_cone(lon, lat, 30, steps=64).area()
            if saved_area is None:
                saved_area = area
            assert_almost_equal(area, saved_area)


def test_fast_area():
    a = np.array(  # Clockwise
        [[ 0.35327617,  0.6351561 , -0.6868571 ],
         [ 0.35295533,  0.63510299, -0.68707112],
         [ 0.35298984,  0.63505081, -0.68710162],
         [ 0.35331262,  0.63510039, -0.68688987],
         [ 0.35327617,  0.6351561 , -0.6868571 ]])

    b = np.array([  # Clockwise
        [ 0.35331737,  0.6351013 , -0.68688658],
        [ 0.3536442 ,  0.63515101, -0.68667239],
        [ 0.35360581,  0.63521041, -0.68663722],
        [ 0.35328338,  0.63515742, -0.68685217],
        [ 0.35328614,  0.63515318, -0.68685467],
        [ 0.35328374,  0.63515279, -0.68685627],
        [ 0.35331737,  0.6351013 , -0.68688658]])

    c = np.array([  # Counterclockwise
         [ 0.35327617,  0.6351561 , -0.6868571 ],
         [ 0.35331262,  0.63510039, -0.68688987],
         [ 0.35298984,  0.63505081, -0.68710162],
         [ 0.35295533,  0.63510299, -0.68707112],
         [ 0.35327617,  0.6351561 , -0.6868571 ]])

    c_inside = [ -0.35327617, -0.6351561 , 0.6868571 ]

    apoly = polygon.SphericalPolygon(a)
    bpoly = polygon.SphericalPolygon(b)
    cpoly = polygon.SphericalPolygon(c, inside=c_inside)

    aarea = apoly.area()
    barea = bpoly.area()
    carea = cpoly.area()

    assert aarea > 0.0 and aarea < 2.0 * np.pi
    assert barea > 0.0 and barea < 2.0 * np.pi
    assert carea > 2.0 * np.pi and carea < 4.0 * np.pi


@pytest.mark.parametrize(
    'repeat_pts', [False, True]
)
def test_convex_hull(repeat_pts):
    lon = (0.02, 0.10, 0.05, 0.03, 0.04, 0.07, 0.00, 0.06, 0.08, 0.13,
           0.08, 0.14, 0.15, 0.12, 0.01, 0.11)
    lat = (0.06, 0.00, 0.05, 0.01, 0.12, 0.08, 0.03, 0.02, 0.04, 0.03,
           0.10, 0.11, 0.01, 0.13, 0.09, 0.07)

    if repeat_pts:
        lon = lon + lon[::-1]
        lat = lat + lat[::-1]

    lon_lat = list(zip(lon, lat))

    points = []
    for l, b in lon_lat:
        points.append(list(vector.lonlat_to_vector(l, b)))
    points = np.asarray(points)

    # The method call
    poly = polygon.SphericalPolygon.convex_hull(points)

    boundary = list(poly.points)[0]
    boundary_lon, boundary_lat = vector.vector_to_lonlat(boundary[:,0],
                                                         boundary[:,1],
                                                         boundary[:,2])
    boundary = list(zip(boundary_lon, boundary_lat))
    on_boundary = []
    for p in lon_lat:
        match = False
        for b in boundary:
            distance = math.sqrt((p[0] - b[0]) ** 2 + (p[1] - b[1]) ** 2)
            if distance < 0.005:
                match = True
                break
        on_boundary.append(match)

    result = [False, True, False, True, True, False, True, False,
              False, False, False, True, True, True, True, False]

    for b, r in zip(on_boundary, result):
        assert b == r, "Polygon boundary has correct points"


@pytest.mark.parametrize('lat', [80.0, -80.0])
def test_convex_hull_around_pole(lat):
    # gh-211: points on a circle around a pole
    points = [vector.lonlat_to_vector(lon, lat) for lon in range(360)]
    poly = polygon.SphericalPolygon.convex_hull(points)

    pole = (0.0, 0.0, np.sign(lat))
    assert poly.contains_point(pole)
    assert len(list(poly.points)[0]) == 361
    cap_area = 2.0 * np.pi * (1.0 - np.sin(np.deg2rad(abs(lat))))
    assert_almost_equal(poly.area(), cap_area, decimal=2)


def test_convex_hull_containing_pole_with_inside_points():
    lon = (0, 90, 180, 270, 45, 135, 225, 315)
    lat = (70, 70, 70, 70, 85, 85, 85, 85)
    points = [vector.lonlat_to_vector(l, b) for l, b in zip(lon, lat)]
    poly = polygon.SphericalPolygon.convex_hull(points)

    assert poly.contains_point((0.0, 0.0, 1.0))
    boundary = list(poly.points)[0][:-1]
    boundary_lon, boundary_lat = vector.vector_to_lonlat(
        boundary[:, 0], boundary[:, 1], boundary[:, 2]
    )
    assert sorted(np.round(boundary_lon) % 360) == [0, 90, 180, 270]
    assert_almost_equal(boundary_lat, 70.0)


def test_math_util_angle_domain():
    assert not np.isfinite(
        great_circle_arc.angle([[0, 0, 0]], [[0, 0, 0]], [[0, 0, 0]])[0]
    )

@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_math_util_length_domain():
    a = [
        [np.nan, 0, 0],
        [np.nan, 0, 0],
        [np.nan, np.nan, np.nan],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, np.nan],
        [0, 0, 0],
        [1, 0, 0]
    ]
    b = [
        [0, 0, np.inf],
        [0, 0, np.inf],
        [0, 0, 0],
        [np.inf, np.inf, np.inf],
        [0, 0, np.inf],
        [0, 0, 0],
        [0, 0, 0],
        [0, 1, 0]
    ]

    for b_i in b[:-1]:
        c = great_circle_arc.length(a, b_i)
        assert np.all(~np.isfinite(c[:-1]))

    c = great_circle_arc.length(a, b[-1])
    assert np.isfinite(c[-1])

    c = great_circle_arc.length(a, b)
    assert np.all(~np.isfinite(c[:-1]))
    assert np.isclose(c[-1], np.pi / 2, rtol=0, atol=1e-15)


def test_math_util_angle_nearly_coplanar_vec():
    # test from issue #222 + extra values
    vectors = [
        5 * [[1.0, 1.0, 1.0]],
        5 * [[1, 0.9999999, 1]],
        [[1, 0.5, 1], [1, 0.15, 1], [1, 0.001, 1], [1, 0.15, 1], [-1, 0.1, -1]]
    ]
    angles = great_circle_arc.angle(*vectors)

    assert_allclose(angles[:-1], np.pi, rtol=0, atol=1e-16)
    assert_allclose(angles[-1], 0, rtol=0, atol=1e-32)


def test_inner1d():
    vectors = [
        [1.0, 1.0, 1.0],
        3 * [1.0 / np.sqrt(3)],
        [1, 0.5, 1],
        [1, 0.15, 1],
        [-1, 0.1, -1]
    ]
    lengths = great_circle_arc._inner1d_np(vectors, vectors)

    assert_allclose(lengths, [3.0, 1.0, 2.25, 2.0225, 2.01], rtol=0, atol=1e-15)


@pytest.mark.skipif(math_util is None, reason="math_util C-ext is missing")
def test_math_util_inner1d():
    vectors = [
        [1.0, 1.0, 1.0],
        3 * [1.0 / np.sqrt(3)],
        [1, 0.5, 1],
        [1, 0.15, 1],
        [-1, 0.1, -1]
    ]
    lengths = math_util.inner1d(vectors, vectors)

    assert_allclose(lengths, [3.0, 1.0, 2.25, 2.0225, 2.01], rtol=0, atol=1e-15)


def test_degenerate_polygon():
    # Test that a polygon with all points the same is degenerate
    points = np.array(4 * [[1, 0, 0]])
    p = polygon.SingleSphericalPolygon(points)
    assert p.is_clockwise() is None
    assert p.inside is None
    assert p._degenerate
    assert p.area() == 0.0

    # Test that a polygon with all points the same is degenerate
    points = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0]])
    p = polygon.SingleSphericalPolygon(points)
    assert p.is_clockwise() is None
    assert p.inside is None
    assert p._degenerate
    assert p.area() == 0.0

    # Test that a polygon with a null vector is degenerate
    # See test_concave_polygon_area() for details on the polygon points and
    # their arrangement.
    sqrt2x2 = 2.0 * math.sqrt(2)
    sqrt3p1 = math.sqrt(3) + 1
    sqrt3m1 = math.sqrt(3) - 1
    sin25 = math.sin(math.radians(25))
    cos25 = math.cos(math.radians(25))
    p1 = np.array([1.0, 0.0, 0.0])
    p2 = np.array([sqrt3p1 / sqrt2x2, sqrt3m1 / sqrt2x2, 0.0])
    p3 = np.array([sqrt3m1 / sqrt2x2, sqrt3p1 / sqrt2x2, 0.0])
    p4 = np.array([sqrt3m1*sqrt3p1 / 8.0, sqrt3p1**2 / 8.0, sqrt3m1 / sqrt2x2])
    p5 = np.array([0.0, 0.0, 0.0])
    p6 = np.array([(sqrt3p1 * cos25) / sqrt2x2, (sqrt3m1 * cos25) / sqrt2x2, sin25])
    p7 = np.array([cos25, 0.0, sin25])
    p8 = np.array([sqrt3p1 / sqrt2x2, 0, sqrt3m1 / sqrt2x2])

    points = np.array([p1, p2, p3, p4, p5, p6, p7, p8])

    p = polygon.SingleSphericalPolygon(points)
    assert p.is_clockwise() is None
    assert p.inside is None
    assert p._degenerate
    assert p.area() == 0.0

    # Test that a polygon on a great circle is degenerate:
    p = polygon.SphericalPolygon.from_lonlat(90 * np.arange(5), 5 * [0])
    assert p._degenerate
    assert p.is_clockwise() is None
    assert None in list(p.inside)
    assert p.area() == 0.0

    # Test that a polygon close to but not on a great circle is not degenerate:
    z = np.sin(np.deg2rad(1e-9))
    pts = np.array([[1, 0, z], [0, 1, z], [-1, 0, z], [0, -1, z], [1, 0, z]])
    p = polygon.SingleSphericalPolygon(pts)

    assert p.is_clockwise()
    assert p.inside is not None
    assert not p._degenerate
    assert p.area() != 0.0


def test_nearly_degenerate_polygon():
    """https://github.com/spacetelescope/spherical_geometry/issues/192"""

    points = [
        (0.87772279707663836, 0.34018023965617028, 0.33746125116734926),
        (0.92276918091486326, 0.36291770695506587, 0.12956765310905877),
        (0.92574575323628161, 0.36907299235098134, -0.082340310189372115),
    ]

    single = polygon.SingleSphericalPolygon(points)
    multi = polygon.SphericalPolygon(points)

    assert single.area() > 0
    assert multi.area() > 0


# TODO make this test pass
@pytest.mark.xfail(reason="https://github.com/spacetelescope/spherical_geometry/issues/278")
def test_polygon_contains_inside_point():
    """https://github.com/spacetelescope/spherical_geometry/issues/278"""

    p1 = polygon.SingleSphericalPolygon.from_cone(90, 0, 100)

    assert p1.contains_point(p1._find_new_inside())
    assert not p1.contains_point(p1._find_new_outside())


def test_concave_polygon_area():
    sqrt2x2 = 2.0 * math.sqrt(2)
    sqrt3p1 = math.sqrt(3) + 1
    sqrt3m1 = math.sqrt(3) - 1
    sin25 = math.sin(math.radians(25))
    cos25 = math.cos(math.radians(25))

    # define points for a concave polygon
    #
    #       p7----p6
    #       |     |
    #       |     |
    #       p8----p5------------p4
    #       |     |             |
    #       |     |             |
    #       p1----p2------------p3
    #
    p1 = np.array([1.0, 0.0, 0.0])
    p2 = np.array([sqrt3p1 / sqrt2x2, sqrt3m1 / sqrt2x2, 0.0])
    p3 = np.array([sqrt3m1 / sqrt2x2, sqrt3p1 / sqrt2x2, 0.0])
    p4 = np.array([sqrt3m1*sqrt3p1 / 8.0, sqrt3p1**2 / 8.0, sqrt3m1 / sqrt2x2])
    p5 = np.array([(sqrt3p1**2) / 8.0, (sqrt3m1 * sqrt3p1) / 8.0, sqrt3m1 / sqrt2x2])
    p6 = np.array([(sqrt3p1 * cos25) / sqrt2x2, (sqrt3m1 * cos25) / sqrt2x2, sin25])
    p7 = np.array([cos25, 0.0, sin25])
    p8 = np.array([sqrt3p1 / sqrt2x2, 0, sqrt3m1 / sqrt2x2])

    area_t = polygon.SingleSphericalPolygon([p1, p2, p3, p4, p5, p6, p7, p8]).area()

    # independently computed area from Mathematica for verification
    area_t_mathematica = 0.40782629738149049
    assert np.allclose(area_t, area_t_mathematica, rtol=1e-15, atol=0.0)

    # a split of the total polygon into two parts
    area_1a = polygon.SingleSphericalPolygon([p5, p6, p7, p8]).area()
    area_2a = polygon.SingleSphericalPolygon([p1, p2, p3, p4, p5, p8]).area()

    # a different split of the total polygon
    area_1b = polygon.SingleSphericalPolygon([p1, p2, p5, p6, p7, p8]).area()
    area_2b = polygon.SingleSphericalPolygon([p2, p3, p4, p5]).area()

    # a different split of the total polygon
    area_1c = polygon.SingleSphericalPolygon([p5, p6, p7, p8]).area()
    area_2c = polygon.SingleSphericalPolygon([p2, p3, p4, p5]).area()
    area_3c = polygon.SingleSphericalPolygon([p1, p2, p5, p8]).area()

    assert np.allclose(area_t, area_1a + area_2a, rtol=1e-15, atol=0.0)
    assert np.allclose(area_t, area_1b + area_2b, rtol=1e-15, atol=0.0)
    assert np.allclose(area_t, area_1c + area_2c + area_3c, rtol=1e-15, atol=0.0)


@pytest.mark.xfail(reason="Currently failing due to issues with graph")
def test_concave_polygon_area_with_multi_union():
    # This is a similar test to test_concave_polygon_area, but it uses
    # multi_union to combine the sub-polygons. The area of the union polygon
    # should match the area of the original concave polygon. However,
    # multi_union raises the following exception:
    #
    #    spherical_geometry.polygon.MalformedPolygonError: union: remove orphan
    #    nodes in module: "spherical_geometry.graph" at line: 426
    #
    # This test is expected to fail due to the above exception. Hopefully
    # this will be resolved in future versions of the library.
    #
    # Once it passes, it can be merged with test_concave_polygon_area().

    sqrt2x2 = 2.0 * math.sqrt(2)
    sqrt3p1 = math.sqrt(3) + 1
    sqrt3m1 = math.sqrt(3) - 1
    sin25 = math.sin(math.radians(25))
    cos25 = math.cos(math.radians(25))

    # define points for a concave polygon
    #
    #       p7----p6
    #       |     |
    #       |     |
    #       p8----p5------------p4
    #       |     |             |
    #       |     |             |
    #       p1----p2------------p3
    #
    p1 = np.array([1.0, 0.0, 0.0])
    p2 = np.array([sqrt3p1 / sqrt2x2, sqrt3m1 / sqrt2x2, 0.0])
    p3 = np.array([sqrt3m1 / sqrt2x2, sqrt3p1 / sqrt2x2, 0.0])
    p4 = np.array([sqrt3m1*sqrt3p1 / 8.0, sqrt3p1**2 / 8.0, sqrt3m1 / sqrt2x2])
    p5 = np.array([(sqrt3p1**2) / 8.0, (sqrt3m1 * sqrt3p1) / 8.0, sqrt3m1 / sqrt2x2])
    p6 = np.array([(sqrt3p1 * cos25) / sqrt2x2, (sqrt3m1 * cos25) / sqrt2x2, sin25])
    p7 = np.array([cos25, 0.0, sin25])
    p8 = np.array([sqrt3p1 / sqrt2x2, 0, sqrt3m1 / sqrt2x2])

    area_t = polygon.SingleSphericalPolygon([p1, p2, p3, p4, p5, p6, p7, p8]).area()

    # independently computed area from Mathematica for verification
    area_t_mathematica = 0.40782629738149049
    assert np.allclose(area_t, area_t_mathematica, rtol=1e-15, atol=0.0)

    # a possible split of the total polygon
    poly1 = polygon.SphericalPolygon([p5, p6, p7, p8])
    poly2 = polygon.SphericalPolygon([p2, p3, p4, p5])
    poly3 = polygon.SphericalPolygon([p1, p2, p5, p8])
    area_1c = poly1.area()
    area_2c = poly2.area()
    area_3c = poly3.area()

    poly_all = polygon.SphericalPolygon.multi_union([poly1, poly2, poly3])

    assert np.allclose(area_t, area_1c + area_2c + area_3c, rtol=1e-15, atol=0.0)
    assert np.allclose(area_t, poly_all.area(), rtol=1e-15, atol=0.0)
