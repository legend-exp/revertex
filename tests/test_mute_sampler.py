from __future__ import annotations

from collections import namedtuple
from unittest.mock import patch

import awkward as ak
import lh5
import numpy as np
import pytest

from revertex.cli import cli
from revertex.generators.mute_sampler import (
    _MUON_MASS_KEV,
    _convert,
    generate_mute_primaries,
)

# the fields of mute_sampler.sampling.Muons that revertex reads
Muons = namedtuple(
    "Muons",
    ("position", "direction", "energy", "pdg", "normalisation", "live_time"),
)

# Two muons in the format MUTE-Sampler returns: positions in [cm], kinetic
# energies in [MeV] and travel directions as unit vectors.
# Muon 1: mu+, 100 GeV, straight down. Muon 2: mu-, 200 GeV, diagonal.
_SAMPLE_MUONS = Muons(
    position=np.array([[-1000.0, 500.0, 1750.0], [2000.0, -1000.0, -1750.0]]),
    direction=np.array([[0.0, 0.0, -1.0], [-0.5, 0.5, -0.707107]]),
    energy=np.array([1.0e5, 2.0e5]),
    pdg=np.array([-13, 13]),
    normalisation=0.10233288276184536,
    live_time=19.542,
)


def test_convert_fields():
    result = _convert(_SAMPLE_MUONS)
    assert set(ak.fields(result)) == {
        "px",
        "py",
        "pz",
        "ekin",
        "time",
        "g4_pid",
        "xloc",
        "yloc",
        "zloc",
    }
    assert len(result) == 2


def test_convert_energy():
    """MUTE-Sampler gives MeV; revertex expects keV."""
    result = _convert(_SAMPLE_MUONS)
    ekin = ak.to_numpy(result.ekin)
    assert ekin[0] == pytest.approx(1.0e8, rel=1e-6)
    assert ekin[1] == pytest.approx(2.0e8, rel=1e-6)


def test_convert_position():
    """MUTE-Sampler gives cm; revertex uses mm (factor 10)."""
    result = _convert(_SAMPLE_MUONS)
    assert ak.to_numpy(result.xloc)[0] == pytest.approx(-10000.0, rel=1e-6)
    assert ak.to_numpy(result.yloc)[0] == pytest.approx(5000.0, rel=1e-6)
    assert ak.to_numpy(result.zloc)[0] == pytest.approx(17500.0, rel=1e-6)


def test_convert_particle_ids():
    result = _convert(_SAMPLE_MUONS)
    pids = ak.to_numpy(result.g4_pid)
    assert pids[0] == -13
    assert pids[1] == 13


def test_convert_momentum_magnitude():
    """Relativistic momentum: |p| = sqrt(ekin*(ekin + 2*m))."""
    result = _convert(_SAMPLE_MUONS)
    ekin = ak.to_numpy(result.ekin)
    px = ak.to_numpy(result.px)
    py = ak.to_numpy(result.py)
    pz = ak.to_numpy(result.pz)

    p_mag = np.sqrt(px**2 + py**2 + pz**2)
    p_expected = np.sqrt(ekin * (ekin + 2 * _MUON_MASS_KEV))
    np.testing.assert_allclose(p_mag, p_expected, rtol=1e-5)


def test_convert_momentum_direction():
    """The unit direction must survive in the momentum vector."""
    result = _convert(_SAMPLE_MUONS)
    px = ak.to_numpy(result.px)
    py = ak.to_numpy(result.py)
    pz = ak.to_numpy(result.pz)

    # muon 1 travels straight down
    assert px[0] == pytest.approx(0.0, abs=1.0)
    assert py[0] == pytest.approx(0.0, abs=1.0)
    assert pz[0] < 0

    # muon 2 travels diagonally, cy/cx = 0.5/-0.5 = -1
    assert py[1] / px[1] == pytest.approx(-1.0, rel=1e-4)
    assert pz[1] < 0


def test_convert_time_is_zero():
    result = _convert(_SAMPLE_MUONS)
    assert np.all(ak.to_numpy(result.time) == 0.0)


def _fake_sample(n_muons, seed, **kwargs):  # noqa: ARG001
    """Return synthetic muons without a MUTE calculation."""
    rng = np.random.default_rng(seed)
    energy = rng.uniform(1e2, 1e6, n_muons)
    cx = rng.uniform(-1, 1, n_muons)
    cy = rng.uniform(-1, 1, n_muons)
    cz = -np.sqrt(np.clip(1 - cx**2 - cy**2, 0, 1))  # downward

    return Muons(
        position=np.column_stack([rng.uniform(-1000, 1000, n_muons) for _ in range(3)]),
        direction=np.column_stack([cx, cy, cz]),
        energy=energy,
        pdg=np.where(rng.integers(0, 2, n_muons) == 0, -13, 13),
        normalisation=0.1023,
        live_time=n_muons / 0.1023,
    )


def test_cli_mute_sample(tmptestdir):
    out_file = str(tmptestdir / "test_mute.lh5")

    with patch("revertex.generators.mute_sampler._sample", side_effect=_fake_sample):
        cli(["-s", "42", "mute-sample", "-o", out_file, "-n", "500"])

    kin = lh5.read("vtx/kin", out_file).view_as("ak")

    assert set(kin.fields) == {
        "px",
        "py",
        "pz",
        "ekin",
        "time",
        "g4_pid",
        "n_part",
        "xloc",
        "yloc",
        "zloc",
    }
    assert len(kin) == 500

    # all particles must be muons
    pids = ak.to_numpy(kin.g4_pid)
    assert np.all((pids == -13) | (pids == 13))

    # one particle per event
    assert np.all(ak.to_numpy(kin.n_part) == 1)

    # the rate and the live time make the file normalisable
    misc = lh5.read("misc", out_file)
    assert misc.normalisation.value == pytest.approx(0.1023)
    assert misc.live_time.value == pytest.approx(500 / 0.1023)
    assert misc.seed.value == 42


def test_cli_mute_sample_draws_seed(tmptestdir):
    """Without --seed, a seed is drawn and written to the file."""
    out_file = str(tmptestdir / "test_mute_no_seed.lh5")

    with patch("revertex.generators.mute_sampler._sample", side_effect=_fake_sample):
        cli(["mute-sample", "-o", out_file, "-n", "10"])

    seed = lh5.read("misc", out_file).seed.value
    assert 0 <= seed < 2**32


def test_mute_sample_without_seed(tmptestdir):
    """The Python interface works without a seed, like the command line."""
    out_file = str(tmptestdir / "test_mute_api_no_seed.lh5")

    with patch("revertex.generators.mute_sampler._sample", side_effect=_fake_sample):
        generate_mute_primaries(10, out_file, seed=None)

    seed = lh5.read("misc", out_file).seed.value
    assert 0 <= seed < 2**32


def test_cli_mute_sample_config_file(tmptestdir):
    """The config file sets options, and a flag overrides it."""
    out_file = str(tmptestdir / "test_mute_config.lh5")
    config = tmptestdir / "mute.yaml"
    config.write_text(f"n_events: 10\nradius: 2000\nout_file: {out_file}\n")

    with patch(
        "revertex.generators.mute_sampler._sample", side_effect=_fake_sample
    ) as fake:
        cli(["-s", "7", "mute-sample", str(config), "-n", "20"])

    kin = lh5.read("vtx/kin", out_file).view_as("ak")
    assert len(kin) == 20

    # the flag wins over the file, the file still supplies the radius
    assert fake.call_args.args[0] == 20
    assert fake.call_args.kwargs["radius"] == 2000


def test_cli_mute_sample_unknown_config_key(tmptestdir):
    config = tmptestdir / "mute_bad.yaml"
    config.write_text("n_events: 10\nnonsense: 1\n")

    with pytest.raises(ValueError, match="nonsense"):
        cli(["mute-sample", str(config), "-o", "unused.lh5"])


def test_cli_mute_sample_needs_out_file(tmptestdir):  # noqa: ARG001
    with pytest.raises(ValueError, match="out_file"):
        cli(["mute-sample", "-n", "10"])
