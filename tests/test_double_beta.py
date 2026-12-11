from __future__ import annotations

import gzip

import awkward as ak
import lh5
import numpy as np
import pytest

from revertex import utils
from revertex.cli import cli
from revertex.generators import double_beta

ME = 510.99895


def _write_spectrum(path, energies_mev, func, endpoint):
    """Write a spectrum in the Kotila-Iachello *_2ds.txt format, with only the
    points with energy sum below `endpoint` (MeV)."""
    lines = []
    for i, e1 in enumerate(energies_mev, start=1):
        for j, e2 in enumerate(energies_mev, start=1):
            if e1 + e2 < endpoint:
                lines.append(f"{i:5d} {j:5d} {e1:7.4f} {e2:7.4f} {func(e1, e2):12.4E}")
    text = "\n".join(lines) + "\n"

    if str(path).endswith(".gz"):
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)


def _directions(arr, i):
    return np.column_stack(
        [arr.px[:, i].to_numpy(), arr.py[:, i].to_numpy(), arr.pz[:, i].to_numpy()]
    )


@pytest.mark.parametrize("name", ["spec_2ds.txt", "spec_2ds.txt.gz"])
def test_read_input_2d_spectrum(tmp_path, name):
    path = tmp_path / name
    energies = np.array([0.1, 0.2, 0.3, 0.4])  # MeV
    _write_spectrum(path, energies, lambda e1, e2: 1 + e1 + 2 * e2, 0.55)

    histo = utils.read_input_2d_spectrum(str(path))
    values = histo.values()

    # grid points (in keV) are the bin centres
    assert np.allclose(histo.axes[0].centers, [100, 200, 300, 400])
    assert np.allclose(histo.axes[0].edges, [50, 150, 250, 350, 450])

    # points in the file
    assert values[0, 1] == pytest.approx(1 + 0.1 + 2 * 0.2)
    assert values[1, 0] == pytest.approx(1 + 0.2 + 2 * 0.1)
    assert values[2, 1] == pytest.approx(1 + 0.3 + 2 * 0.2)
    # points above the endpoint are not in the file
    assert values[2, 2] == 0
    assert values[3, 3] == 0

    histo_kev = utils.read_input_2d_spectrum(str(path), eunit="keV")
    assert np.allclose(histo_kev.axes[0].centers, energies)


def test_read_input_2d_spectrum_comments_and_single_point(tmp_path):
    path = tmp_path / "single_2ds.txt"
    path.write_text("# a comment\n    3     2  0.0030  0.0020   1.0E+00\n")
    histo = utils.read_input_2d_spectrum(str(path))

    # grid of three 1 keV bins per axis, starting at 0.5 keV
    assert np.allclose(histo.axes[0].edges, [0.5, 1.5, 2.5, 3.5])
    assert histo.values()[2, 1] == 1
    assert histo.values().sum() == 1


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("1 1 0.1 0.1\n", "5 columns"),
        ("1 1 0.1 0.1 nan\n", "not finite"),
        ("0 1 0.0 0.1 1\n", "positive integers"),
        ("1.5 1 0.15 0.1 1\n", "positive integers"),
        # not a uniform grid
        ("1 1 0.1 0.1 1\n2 1 0.25 0.1 1\n", "index \\* step"),
        # different steps for the two particles
        ("1 1 0.1 0.2 1\n", "index \\* step"),
        ("1 1 0.1 0.1 1\n2 1 0.2 0.1 -1\n", "negative"),
        ("1 1 0.1 0.1 0\n2 1 0.2 0.1 0\n", "no positive"),
        ("1 1 0.1 0.1 1\n1 1 0.1 0.1 2\n", "more than once"),
    ],
)
def test_read_input_2d_spectrum_invalid(tmp_path, text, match):
    path = tmp_path / "bad_2ds.txt"
    path.write_text(text)
    with pytest.raises(ValueError, match=match) as err:
        utils.read_input_2d_spectrum(str(path))
    # the message names the file
    assert str(path) in str(err.value)


def test_read_input_2d_spectrum_invalid_unit(tmp_path):
    path = tmp_path / "spec_2ds.txt"
    path.write_text("1 1 0.1 0.1 1\n")
    with pytest.raises(ValueError, match="eunits"):
        utils.read_input_2d_spectrum(str(path), eunit="GeV")


def test_validate_2d_spectrum():
    # valid: 1 keV grid in MeV, with a missing point
    utils.validate_2d_spectrum(
        np.array([[1, 1, 0.001, 0.001, 0.0], [2, 1, 0.002, 0.001, 1.0]])
    )

    with pytest.raises(ValueError, match="5 columns"):
        utils.validate_2d_spectrum(np.array([1, 1, 0.001, 0.001, 1.0]))

    with pytest.raises(ValueError, match="negative"):
        utils.validate_2d_spectrum(np.array([[1, 1, 0.001, 0.001, -1.0]]))


def test_electron_beta():
    assert double_beta.electron_beta(0) == 0
    # T = m_e gives gamma = 2
    assert double_beta.electron_beta(ME) == pytest.approx(np.sqrt(3) / 2)


@pytest.mark.parametrize("a", [-1.0, -0.6, 0.0, 1e-8, 0.5, 1.0])
def test_sample_cos_theta(a):
    cos_theta = double_beta.sample_cos_theta(np.full(400_000, a), seed=3)
    assert np.all(np.abs(cos_theta) <= 1)

    # for dN/dcos ~ 1 + a cos: <cos> = a/3 and <cos^2> = 1/3
    assert np.mean(cos_theta) == pytest.approx(a / 3, abs=0.003)
    assert np.mean(cos_theta**2) == pytest.approx(1 / 3, abs=0.003)

    with pytest.raises(ValueError, match="between -1 and 1"):
        double_beta.sample_cos_theta([1.5])


def test_generate_double_beta_kinematics(tmp_path):
    # spectrum that is zero except at (T1, T2) = (1000, 500) keV
    path = tmp_path / "point_2ds.txt"
    energies = np.arange(0.1, 2.05, 0.1)  # MeV
    _write_spectrum(
        path,
        energies,
        lambda e1, e2: float(np.isclose(e1, 1.0) and np.isclose(e2, 0.5)),
        2.15,
    )
    histo = utils.read_input_2d_spectrum(str(path))

    n = 200_000
    arr = double_beta.generate_double_beta_kinematics(n, spectrum=histo, seed=5)

    assert len(arr) == n
    assert np.all(arr.g4_pid.to_numpy() == 11)
    assert np.all(arr.time.to_numpy() == 0)

    # energies uniform within the bin around the grid point
    t1, t2 = arr.ekin[:, 0].to_numpy(), arr.ekin[:, 1].to_numpy()
    assert np.all((t1 >= 950) & (t1 < 1050))
    assert np.all((t2 >= 450) & (t2 < 550))

    d1, d2 = _directions(arr, 0), _directions(arr, 1)
    assert np.allclose(np.linalg.norm(d1, axis=1), 1)
    assert np.allclose(np.linalg.norm(d2, axis=1), 1)

    # first electron isotropic
    assert np.all(np.abs(d1.mean(axis=0)) < 0.01)

    # angular correlation 1 - beta1 beta2 cos: <cos> = -beta1 beta2 / 3
    beta12 = double_beta.electron_beta(t1) * double_beta.electron_beta(t2)
    cos_theta = np.sum(d1 * d2, axis=1)
    assert np.mean(cos_theta) == pytest.approx(-np.mean(beta12) / 3, abs=0.005)

    # uniform azimuth: the component of d2 perpendicular to d1 averages to zero
    perp = d2 - cos_theta[:, None] * d1
    assert np.all(np.abs(perp.mean(axis=0)) < 0.01)


def test_energy_spectrum(tmp_path):
    # summed energy follows the input spectrum
    path = tmp_path / "spec_2ds.txt"
    energies = np.arange(0.01, 2.04, 0.01)  # MeV
    _write_spectrum(path, energies, lambda e1, e2: max(2.04 - e1 - e2, 0) ** 5, 2.045)
    histo = utils.read_input_2d_spectrum(str(path))

    arr = double_beta.generate_double_beta_kinematics(200_000, spectrum=histo, seed=2)
    t_sum = arr.ekin[:, 0].to_numpy() + arr.ekin[:, 1].to_numpy()

    centres = histo.axes[0].centers
    expected = np.sum(histo.values() * (centres[:, None] + centres[None, :])) / np.sum(
        histo.values()
    )
    assert np.mean(t_sum) == pytest.approx(expected, abs=2)


def test_reproducible(tmp_path):
    path = tmp_path / "spec_2ds.txt"
    _write_spectrum(path, np.arange(0.1, 2.05, 0.1), lambda e1, e2: e1 * e2, 2.15)
    histo = utils.read_input_2d_spectrum(str(path))

    a = double_beta.generate_double_beta_kinematics(100, spectrum=histo, seed=7)
    b = double_beta.generate_double_beta_kinematics(100, spectrum=histo, seed=7)
    assert np.all(a.ekin.to_numpy() == b.ekin.to_numpy())
    assert np.all(a.px.to_numpy() == b.px.to_numpy())


def test_save_and_cli(tmp_path):
    spec = tmp_path / "spec_2ds.txt.gz"
    _write_spectrum(spec, np.arange(0.1, 2.05, 0.1), lambda e1, e2: e1 * e2, 2.15)

    out = tmp_path / "double_beta.lh5"
    cli(
        [
            "--seed",
            "1",
            "double-beta-kin",
            "-i",
            str(spec),
            "-o",
            str(out),
            "-n",
            "1000",
        ]
    )
    tbl = lh5.read("vtx/kin", str(out))

    # two rows per decay: n_part = 2 then 0
    n_part = tbl["n_part"].nda
    assert len(n_part) == 2000
    assert np.all(n_part[0::2] == 2)
    assert np.all(n_part[1::2] == 0)
    assert tbl["ekin"].attrs["units"] == "keV"


# decays with a photon: 3D spectrum (T1, T2, Eg)

Q_TEST = 300.0  # keV
PHOTON_BINS = [(0, 0), (1, 10), (10, 50), (50, 100)]  # keV, (0, 0) is no photon


def _write_3d_spectrum(path, *, q=Q_TEST, scale=1.0, photon_value=0.1):
    """Write a 3D spectrum in keV / `scale`, with bins of different sizes: 10 keV
    electron bins without photon (value 1), 20 keV with a photon (value
    `photon_value`). Only bins with T1_lo + T2_lo + Eg_lo below `q`."""
    rows = []
    for lo, hi in PHOTON_BINS:
        step = 10.0 if hi == 0 else 20.0
        value = 1.0 if hi == 0 else photon_value
        for t1 in np.arange(0, q, step):
            for t2 in np.arange(0, q, step):
                if t1 + t2 + lo < q:
                    rows.append([t1, t1 + step, t2, t2 + step, lo, hi, value])
    data = np.array(rows)
    data[:, :6] /= scale
    text = "# T1_lo T1_hi T2_lo T2_hi Eg_lo Eg_hi value\n" + "\n".join(
        " ".join(f"{x:.6g}" for x in row) for row in data
    )

    if str(path).endswith(".gz"):
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)
    return data


@pytest.mark.parametrize("name", ["spec_3d.txt", "spec_3d.txt.gz"])
def test_read_input_3d_spectrum(tmp_path, name):
    path = tmp_path / name
    data = _write_3d_spectrum(path, scale=1e3)  # file in MeV

    spec = utils.read_input_3d_spectrum(str(path))
    assert len(spec.value) == len(data)
    assert np.allclose(spec.t1_lo, data[:, 0] * 1e3)
    assert np.allclose(spec.t1_hi, data[:, 1] * 1e3)
    assert np.allclose(spec.t2_hi, data[:, 3] * 1e3)
    assert np.allclose(spec.eg_hi, data[:, 5] * 1e3)
    assert set(np.round(spec.eg_lo, 6)) == {0, 1, 10, 50}
    # electron bins of 10 keV without photon and 20 keV with a photon
    width = spec.t1_hi - spec.t1_lo
    assert np.allclose(width[spec.eg_hi == 0], 10)
    assert np.allclose(width[spec.eg_hi > 0], 20)

    spec_kev = utils.read_input_3d_spectrum(str(path), eunit="keV")
    assert np.allclose(spec_kev.t1_hi, data[:, 1])


def test_read_input_3d_spectrum_drops_empty_bins(tmp_path):
    path = tmp_path / "spec_3d.txt"
    path.write_text("0 10 0 10 0 0 1\n0 10 10 20 0 0 0\n0 10 0 10 1 5 2\n")
    spec = utils.read_input_3d_spectrum(str(path), eunit="keV")
    assert np.all(spec.value == [1, 2])
    assert np.all(spec.eg_hi == [0, 5])


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("0 10 0 10 0 0\n", "7 columns"),
        ("0 10 0 10 0 0 nan\n", "not finite"),
        # electron edges
        ("-10 0 0 10 0 0 1\n", "0 <= T_lo < T_hi"),
        ("10 0 0 10 0 0 1\n", "0 <= T_lo < T_hi"),
        ("0 10 5 5 0 0 1\n", "0 <= T_lo < T_hi"),
        # photon bins
        ("0 10 0 10 0 5 1\n", "0 < Eg_lo < Eg_hi"),
        ("0 10 0 10 5 5 1\n", "0 < Eg_lo < Eg_hi"),
        # overlapping bins: same bin twice, nested, overlapping photon bins
        ("0 10 0 10 1 5 1\n0 10 0 10 1 5 2\n", "overlap"),
        ("0 10 0 10 0 0 1\n2 4 2 4 0 0 1\n", "overlap"),
        ("0 10 0 10 1 5 1\n5 15 5 15 1 5 1\n0 10 0 10 4 8 1\n", "overlap"),
        ("0 10 0 10 0 0 -1\n", "negative"),
        ("0 10 0 10 0 0 0\n", "no positive"),
    ],
)
def test_read_input_3d_spectrum_invalid(tmp_path, text, match):
    path = tmp_path / "bad_3d.txt"
    path.write_text(text)
    with pytest.raises(ValueError, match=match) as err:
        utils.read_input_3d_spectrum(str(path), eunit="keV")
    assert str(path) in str(err.value)


def test_read_input_3d_spectrum_bins_of_different_sizes(tmp_path):
    # a 2 keV bin and 1 keV bins that tile the rest of [0, 3] x [0, 3], a photon
    # bin with the same electron edges, and bins that only touch
    path = tmp_path / "spec_3d.txt"
    path.write_text(
        "0 2 0 2 0 0 4\n2 3 0 1 0 0 1\n2 3 1 2 0 0 1\n0 1 2 3 0 0 1\n"
        "1 2 2 3 0 0 1\n2 3 2 3 0 0 1\n0 2 0 2 1 5 1\n0 2 0 2 5 6 1\n"
    )
    spec = utils.read_input_3d_spectrum(str(path), eunit="keV")
    assert len(spec.value) == 8


def test_boxes_overlap():
    def overlap(boxes):
        b = np.array(boxes, dtype=float)
        return utils._boxes_overlap(b[:, 0::2], b[:, 1::2])

    # touching on a face, edge or corner is not an overlap
    assert not overlap([[0, 1, 0, 1, 0, 1], [1, 2, 0, 1, 0, 1], [1, 2, 1, 2, 1, 2]])
    # crossing bars, nested boxes, shared corner volume
    assert overlap([[0, 3, 1, 2, 0, 1], [1, 2, 0, 3, 0, 1]])
    assert overlap([[0, 4, 0, 4, 0, 4], [1, 2, 1, 2, 1, 2]])
    assert overlap([[0, 2, 0, 2, 0, 2], [1, 3, 1, 3, 1, 3]])

    # random boxes on a small grid, against a comparison of all pairs
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.integers(2, 12)
        lo = rng.integers(0, 6, (n, 3)).astype(float)
        hi = lo + rng.integers(1, 4, (n, 3))
        expected = any(
            np.all(np.maximum(lo[i], lo[j]) < np.minimum(hi[i], hi[j]))
            for i in range(n)
            for j in range(i + 1, n)
        )
        assert utils._boxes_overlap(lo, hi) == expected


def test_generate_double_beta_gamma_kinematics(tmp_path):
    path = tmp_path / "spec_3d.txt"
    _write_3d_spectrum(path)
    spec = utils.read_input_3d_spectrum(str(path), eunit="keV")

    n = 40_000
    arr = double_beta.generate_double_beta_gamma_kinematics(n, spectrum=spec, seed=4)
    assert len(arr) == n

    n_part = ak.num(arr.ekin).to_numpy()
    assert set(n_part) == {2, 3}
    has_photon = n_part == 3
    expected = spec.value[spec.eg_hi > 0].sum() / spec.value.sum()
    assert np.mean(has_photon) == pytest.approx(expected, abs=0.005)

    pid = arr.g4_pid
    assert np.all(pid[:, 0].to_numpy() == 11)
    assert np.all(pid[:, 1].to_numpy() == 11)
    assert np.all(pid[has_photon][:, 2].to_numpy() == 22)

    # energies within the bins: T1 + T2 + Eg below Q plus the bin widths
    ekin = arr.ekin
    assert np.all(ak.sum(ekin, axis=1).to_numpy() < Q_TEST + 40 + 50)
    eg = ekin[has_photon][:, 2].to_numpy()
    assert np.all((eg >= 1) & (eg <= 100))

    # unit directions, electron correlation as without a photon
    norm = np.sqrt(
        ak.flatten(arr.px) ** 2 + ak.flatten(arr.py) ** 2 + ak.flatten(arr.pz) ** 2
    )
    assert np.allclose(norm.to_numpy(), 1)
    d1, d2 = _directions(arr, 0), _directions(arr, 1)
    t1, t2 = ekin[:, 0].to_numpy(), ekin[:, 1].to_numpy()
    beta12 = double_beta.electron_beta(t1) * double_beta.electron_beta(t2)
    assert np.mean(np.sum(d1 * d2, axis=1)) == pytest.approx(
        -np.mean(beta12) / 3, abs=0.01
    )

    # the photon direction is isotropic and independent of the electrons
    g = np.column_stack(
        [arr.px[has_photon][:, 2], arr.py[has_photon][:, 2], arr.pz[has_photon][:, 2]]
    )
    assert np.allclose(np.mean(g, axis=0), 0, atol=0.03)
    assert np.mean(g[:, 2] ** 2) == pytest.approx(1 / 3, abs=0.02)
    assert np.mean(np.sum(g * d1[has_photon], 1)) == pytest.approx(0, abs=0.03)


def test_sample_energies_3d():
    # two bins of different sizes, one with a photon: energies uniform in each
    spec = utils.Spectrum3D(
        t1_lo=np.array([0.0, 100.0]),
        t1_hi=np.array([1.0, 140.0]),
        t2_lo=np.array([200.0, 0.0]),
        t2_hi=np.array([210.0, 20.0]),
        eg_lo=np.array([0.0, 10.0]),
        eg_hi=np.array([0.0, 50.0]),
        value=np.array([3.0, 1.0]),
    )
    t1, t2, eg = double_beta.sample_energies_3d(100_000, spectrum=spec, seed=1)

    first = eg == 0
    assert np.mean(first) == pytest.approx(0.75, abs=0.005)
    assert np.all((t1[first] >= 0) & (t1[first] < 1))
    assert np.all((t2[first] >= 200) & (t2[first] < 210))
    assert np.all((t1[~first] >= 100) & (t1[~first] < 140))
    assert np.all((eg[~first] >= 10) & (eg[~first] < 50))
    assert np.mean(t1[~first]) == pytest.approx(120, abs=0.3)
    assert np.mean(eg[~first]) == pytest.approx(30, abs=0.3)


def test_reproducible_with_photon(tmp_path):
    path = tmp_path / "spec_3d.txt"
    _write_3d_spectrum(path)
    spec = utils.read_input_3d_spectrum(str(path), eunit="keV")
    a = double_beta.generate_double_beta_gamma_kinematics(500, spectrum=spec, seed=7)
    b = double_beta.generate_double_beta_gamma_kinematics(500, spectrum=spec, seed=7)
    assert ak.all(a.ekin == b.ekin)
    assert ak.all(a.px == b.px)


def test_save_and_cli_with_photon(tmp_path):
    spec = tmp_path / "spec_3d.txt.gz"
    _write_3d_spectrum(spec, photon_value=1.0)

    out = tmp_path / "double_beta_gamma.lh5"
    cli(
        [
            "--seed",
            "1",
            "double-beta-kin",
            "-i",
            str(spec),
            "-o",
            str(out),
            "-n",
            "1000",
            "-e",
            "keV",
            "--with-photon",
        ]
    )
    tbl = lh5.read("vtx/kin", str(out))
    n_part = tbl["n_part"].nda
    pid = tbl["g4_pid"].nda

    # n_part on the first row of each decay, 2 or 3, and the rows add up
    first = n_part > 0
    assert first.sum() == 1000
    assert set(n_part[first]) == {2, 3}
    assert n_part.sum() == len(n_part)
    assert np.all(pid[n_part == 3] == 11)
    assert np.sum(pid == 22) == np.sum(n_part == 3)
    assert tbl["ekin"].attrs["units"] == "keV"
