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


# radiative corrections: 3D spectrum (T1, T2, Eg)

Q_TEST = 300.0  # keV
PHOTON_BINS = [(0, 0), (1, 10), (10, 50), (50, 100)]  # keV, (0, 0) is no photon


def _write_3d_spectrum(path, *, step=20.0, q=Q_TEST, scale=1.0, photon_value=0.1):
    """Write a 3D spectrum in keV / `scale`: value 1 without photon, `photon_value`
    with a photon, only bins with T1_lo + T2_lo + Eg_lo below `q`."""
    rows = []
    n = int(q // step)
    for i in range(n):
        for j in range(n):
            for lo, hi in PHOTON_BINS:
                if (i + j) * step + lo < q:
                    value = 1.0 if hi == 0 else photon_value
                    rows.append(
                        [
                            i * step,
                            (i + 1) * step,
                            j * step,
                            (j + 1) * step,
                            lo,
                            hi,
                            value,
                        ]
                    )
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
    assert spec.step == pytest.approx(20)
    assert len(spec.value) == len(data)
    assert np.allclose(spec.t1_lo, data[:, 0] * 1e3)
    assert np.allclose(spec.eg_hi, data[:, 5] * 1e3)
    assert set(np.round(spec.eg_lo, 6)) == {0, 1, 10, 50}

    spec_kev = utils.read_input_3d_spectrum(str(path), eunit="keV")
    assert spec_kev.step == pytest.approx(0.02)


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
        # electron bins of different widths, or not on the grid
        ("0 10 0 20 0 0 1\n", "one width"),
        ("5 15 0 10 0 0 1\n", "one width"),
        ("-10 0 0 10 0 0 1\n", "one width"),
        ("10 0 0 10 0 0 1\n", "one width"),
        # photon bins
        ("0 10 0 10 0 5 1\n", "0 < Eg_lo < Eg_hi"),
        ("0 10 0 10 5 5 1\n", "0 < Eg_lo < Eg_hi"),
        ("0 10 0 10 1 5 1\n0 10 0 10 4 8 1\n", "overlap"),
        ("0 10 0 10 0 0 -1\n", "negative"),
        ("0 10 0 10 0 0 0\n", "no positive"),
        ("0 10 0 10 1 5 1\n0 10 0 10 1 5 2\n", "more than once"),
    ],
)
def test_read_input_3d_spectrum_invalid(tmp_path, text, match):
    path = tmp_path / "bad_3d.txt"
    path.write_text(text)
    with pytest.raises(ValueError, match=match) as err:
        utils.read_input_3d_spectrum(str(path), eunit="keV")
    assert str(path) in str(err.value)


def test_photon_angular_distribution():
    # reference values from an independent implementation of Eqs. 90-93 of
    # arXiv:2610.28742, checked there against the angle-integrated photon
    # spectrum (Eq. 94)
    for args, expected in [
        ((800, 300, 0.3, 50, 0.5, 1.0), 5.543552161813436),
        ((100, 1500, -0.7, 200, -0.2, 2.5), 0.29747279258475084),
        ((1000, 800, 0.9, 10, 0.95, 0.1), 0.9519912850926052),
    ]:
        assert double_beta.photon_angular_distribution(*args) == pytest.approx(expected)

    # not negative over all directions
    cos_t, phi = np.meshgrid(np.linspace(-1, 1, 101), np.linspace(0, 2 * np.pi, 73))
    for t1, t2, cos12, eg in [
        (800, 300, 0.3, 50),
        (20, 1900, -1, 100),
        (500, 500, 1, 1),
    ]:
        g = double_beta.photon_angular_distribution(t1, t2, cos12, eg, cos_t, phi)
        assert np.all(g >= -1e-12)


def test_sample_photon_direction():
    n = 40_000
    t1, t2, cos12, eg = 800.0, 300.0, 0.3, 50.0
    d = double_beta.sample_photon_direction(
        np.full(n, t1), np.full(n, t2), np.full(n, cos12), np.full(n, eg), seed=2
    )
    assert np.allclose(np.linalg.norm(d, axis=1), 1)

    # cos of the angle to electron 1, against the distribution integrated over phi
    cos_t = np.linspace(-1, 1, 2001)
    phi = np.linspace(0, 2 * np.pi, 721)
    g = double_beta.photon_angular_distribution(
        t1, t2, cos12, eg, cos_t[:, None], phi[None, :]
    )
    marginal = np.trapezoid(g, phi, axis=1)
    marginal /= np.trapezoid(marginal, cos_t)

    edges = np.linspace(-1, 1, 41)
    counts, _ = np.histogram(d[:, 2], edges)
    centres = (edges[1:] + edges[:-1]) / 2
    expected = n * np.diff(edges) * np.interp(centres, cos_t, marginal)
    chi2 = np.sum((counts - expected) ** 2 / expected)
    assert chi2 / len(counts) < 1.5

    # the azimuth around electron 1 is not uniform: electron 2 is at phi = 0
    assert np.mean(d[:, 0]) > 0.05


def test_generate_double_beta_gamma_kinematics(tmp_path):
    path = tmp_path / "spec_3d.txt"
    _write_3d_spectrum(path)
    spec = utils.read_input_3d_spectrum(str(path), eunit="keV")

    n = 40_000
    arr = double_beta.generate_double_beta_gamma_kinematics(
        n, spectrum=spec, q_value=Q_TEST, seed=4
    )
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

    # energy is conserved, photon energies within the photon bins
    ekin = arr.ekin
    assert np.all(ak.sum(ekin, axis=1).to_numpy() <= Q_TEST)
    eg = ekin[has_photon][:, 2].to_numpy()
    assert np.all((eg >= 1) & (eg <= 100))

    # unit directions, electron correlation as without radiative corrections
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

    # the photon is emitted preferentially close to an electron
    g = np.column_stack(
        [arr.px[has_photon][:, 2], arr.py[has_photon][:, 2], arr.pz[has_photon][:, 2]]
    )
    cos_near = np.maximum(np.sum(g * d1[has_photon], 1), np.sum(g * d2[has_photon], 1))
    assert np.mean(cos_near) > 0.3


def test_sample_energies_3d_endpoint():
    # one bin without photon that crosses the endpoint: T1 + T2 <= Q, and the
    # neutrino factor (Q - T1 - T2)^5 pushes the events away from it
    spec = utils.Spectrum3D(
        t1_lo=np.array([140.0]),
        t2_lo=np.array([140.0]),
        eg_lo=np.array([0.0]),
        eg_hi=np.array([0.0]),
        value=np.array([1.0]),
        step=20.0,
    )
    t1, t2, eg = double_beta.sample_energies_3d(
        100_000, spectrum=spec, q_value=Q_TEST, seed=1
    )
    assert np.all(eg == 0)
    assert np.all(t1 + t2 <= Q_TEST)
    assert np.all((t1 >= 140) & (t1 < 160))

    # T1 + T2 has a triangular density in the bin, so u = Q - T1 - T2 has density
    # (20 - u) u^5 for u in [0, 20] keV, with mean 15 keV
    u = Q_TEST - t1 - t2
    assert np.mean(u) == pytest.approx(15, abs=0.1)


def test_generate_double_beta_gamma_errors(tmp_path):
    path = tmp_path / "spec_3d.txt"
    _write_3d_spectrum(path)
    spec = utils.read_input_3d_spectrum(str(path), eunit="keV")
    with pytest.raises(ValueError, match="above the Q-value"):
        double_beta.generate_double_beta_gamma_kinematics(
            10, spectrum=spec, q_value=200, seed=1
        )


def test_reproducible_radiative(tmp_path):
    path = tmp_path / "spec_3d.txt"
    _write_3d_spectrum(path)
    spec = utils.read_input_3d_spectrum(str(path), eunit="keV")
    a = double_beta.generate_double_beta_gamma_kinematics(
        500, spectrum=spec, q_value=Q_TEST, seed=7
    )
    b = double_beta.generate_double_beta_gamma_kinematics(
        500, spectrum=spec, q_value=Q_TEST, seed=7
    )
    assert ak.all(a.ekin == b.ekin)
    assert ak.all(a.px == b.px)


def test_save_and_cli_radiative(tmp_path):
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
            "--radiative",
            "--q-value",
            str(Q_TEST),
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


def test_save_radiative_needs_q_value(tmp_path):
    spec = tmp_path / "spec_3d.txt"
    _write_3d_spectrum(spec)
    out = str(tmp_path / "out.lh5")
    with pytest.raises(ValueError, match="q_value"):
        double_beta.save_double_beta_kinematics(10, str(spec), out, radiative=True)
    with pytest.raises(ValueError, match="q_value"):
        double_beta.save_double_beta_kinematics(10, str(spec), out, q_value=300)
