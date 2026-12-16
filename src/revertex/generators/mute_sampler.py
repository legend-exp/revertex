from __future__ import annotations

import logging
import secrets
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import awkward as ak
import lh5
import numpy as np
from lgdo import types

from revertex.core import convert_output_kin

log = logging.getLogger(__name__)

# muon rest mass in keV
_MUON_MASS_KEV = 105_658.4

# surface flux options that MUTE-Sampler passes on to MUTE
_FLUX_KEYS = (
    "model",
    "primary_model",
    "interaction_model",
    "atmosphere",
    "location",
    "month",
)

# the options that daemonflux refuses, because it fixes these models itself
_MCEQ_KEYS = ("primary_model", "interaction_model", "atmosphere", "month")


def generate_mute_primaries(
    n_muons: int,
    out_file: str,
    seed: int | None = None,
    *,
    lab: str | None = None,
    overburden: str | None = None,
    mountain: str | None = None,
    vertical_depth: float | None = None,
    medium: str | None = None,
    density: float | None = None,
    scale: float = 1.0,
    volume: str | None = None,
    radius: float | None = None,
    dimensions: Sequence[float] | None = None,
    azimuth_offset: float | None = None,
    verbose: int = 1,
    **flux_kwargs: Any,
) -> None:
    """Generate underground muon kinematics with MUTE-Sampler and save to LH5.

    Samples muons from the MUTE underground flux with
    `MUTE-Sampler <https://github.com/MoritzNeuberger/MUTE-Sampler>`__, and
    writes kinematic and position data to an LH5 file in the remage vtx format.
    The rate through the sampling surface and the live time go into the group
    ``misc`` of the same file.

    Every option that is ``None`` keeps the default of MUTE or of MUTE-Sampler.

    Parameters
    ----------
    n_muons
        Total number of muons to generate.
    out_file
        Path to the output LH5 file.
    seed
        Seed for the random number generator of MUTE-Sampler. A seed is drawn
        at random when this is ``None``. The seed that was used always goes to
        the output file.
    lab
        Name of the laboratory.
    overburden
        Either ``"flat"`` or ``"mountain"``.
    mountain
        Mountain profile name or file. Required for a mountain overburden.
    vertical_depth
        Vertical depth [km.w.e.]. Used for a flat overburden.
    medium
        The rock or water above the laboratory.
    density
        Density of the medium [g cm^-3].
    scale
        Scale factor on every slant depth. This is how a density uncertainty
        enters.
    volume
        Shape of the sampling surface, either ``"sphere"`` or ``"cuboid"``.
    radius
        Radius of the sampling sphere [cm].
    dimensions
        Side lengths of the sampling cuboid [cm], as three values.
    azimuth_offset
        Angle [degrees] that is added to the map azimuth to give the azimuth of
        the simulation. It turns the mountain to face the right way.
    verbose
        How much MUTE and MUTE-Sampler report. MUTE accepts 0, 1 or 2.
    flux_kwargs
        Surface flux options for MUTE: ``model``, ``primary_model``,
        ``interaction_model``, ``atmosphere``, ``location`` and ``month``.
    """
    # an unset seed is drawn here, not in MUTE-Sampler, so that the run reports
    # it and writes it to the output file. Two runs are then independent.
    if seed is None:
        seed = secrets.randbelow(2**32)
        log.info("No seed was given. Drew %d.", seed)

    _check_options(overburden, mountain, flux_kwargs)

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)

    muons = _sample(
        n_muons,
        seed,
        lab=lab,
        overburden=overburden,
        mountain=mountain,
        vertical_depth=vertical_depth,
        medium=medium,
        density=density,
        scale=scale,
        volume=volume,
        radius=radius,
        dimensions=dimensions,
        azimuth_offset=azimuth_offset,
        verbose=verbose,
        **flux_kwargs,
    )

    kin_lh5 = convert_output_kin(_convert(muons), include_positions=True, lunit="mm")
    lh5.write(kin_lh5, "vtx/kin", out_file, wo_mode="of")

    misc = types.Struct(
        {
            "normalisation": types.Scalar(float(muons.normalisation)),
            "live_time": types.Scalar(float(muons.live_time)),
            "seed": types.Scalar(int(seed)),
        }
    )
    lh5.write(misc, "misc", out_file, wo_mode="append")

    msg = "Wrote %d muons to %s, a rate of %.4e (s)^-1 and a live time of %.4e s"
    log.info(msg, n_muons, out_file, muons.normalisation, muons.live_time)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _check_options(
    overburden: str | None, mountain: str | None, flux_kwargs: dict[str, Any]
) -> None:
    """Reject the two option combinations that MUTE does not report clearly."""
    if overburden == "mountain" and mountain is None:
        msg = "A mountain overburden needs a profile. Give the mountain option."
        raise ValueError(msg)

    # daemonflux is the default model of MUTE-Sampler, not of MUTE
    if (flux_kwargs.get("model") or "daemonflux") == "daemonflux":
        named = sorted(key for key in _MCEQ_KEYS if flux_kwargs.get(key) is not None)
        if named:
            msg = (
                f"daemonflux refuses the MCEq options {', '.join(named)}. "
                "It fixes the primary and interaction models itself. "
                "Remove them, or select the mceq model."
            )
            raise ValueError(msg)


def _sample(
    n_muons: int,
    seed: int,
    *,
    lab: str | None,
    overburden: str | None,
    mountain: str | None,
    vertical_depth: float | None,
    medium: str | None,
    density: float | None,
    scale: float,
    volume: str | None,
    radius: float | None,
    dimensions: Sequence[float] | None,
    azimuth_offset: float | None,
    verbose: int,
    **flux_kwargs: Any,
) -> Any:
    """Set the MUTE options and return the sampled muons.

    MUTE and MUTE-Sampler keep their options in module variables, so the setters
    must run before the sampling. The reset at the start is what makes an option
    that is ``None`` mean the MUTE default, and not the value of an earlier call
    in the same process. The reset also drops the flux tensor that MUTE caches,
    so every call pays the flux calculation again.

    MUTE is imported here and not at the top of the module, because it pulls in
    MCEq and PROPOSAL, which are slow to import, and ``revertex --help`` must
    not pay for that.
    """
    import mute.constants as mtc  # noqa: PLC0415
    import mute_sampler.constants as mtsc  # noqa: PLC0415
    import mute_sampler.sampling as mtss  # noqa: PLC0415

    # these reset every option to its default. They must run before the setters
    # below, because they also reset the verbosity and the output setting.
    mtc.clear()
    mtsc.clear()

    mtc.set_verbose(min(verbose, 2))

    # MUTE writes files of its own otherwise
    mtc.set_output(False)

    if lab is not None:
        mtc.set_lab(lab)
    if overburden is not None:
        mtc.set_overburden(overburden)
    if medium is not None:
        mtc.set_medium(medium)
    if density is not None:
        mtc.set_reference_density(density)

    if mtc.get_overburden() == "mountain":
        mtc.load_mountain(mountain, scale=scale)
    else:
        depth = (
            vertical_depth if vertical_depth is not None else mtc.get_vertical_depth()
        )
        mtc.set_vertical_depth(depth * scale)

    if volume is not None:
        mtsc.set_volume(volume)
    if radius is not None:
        mtsc.set_radius(radius)
    if dimensions is not None:
        mtsc.set_dimensions(dimensions)
    if azimuth_offset is not None:
        mtsc.set_azimuth_offset(azimuth_offset)

    mtsc.set_n_sample(n_muons)
    mtsc.set_seed(seed)

    kwargs = {
        key: flux_kwargs[key] for key in _FLUX_KEYS if flux_kwargs.get(key) is not None
    }

    return mtss.sample_u_muons(**kwargs)


def _convert(muons: Any) -> ak.Array:
    """Convert sampled muons to the revertex kinematics and position columns.

    MUTE-Sampler gives the kinetic energy in MeV, the start position in cm and
    the travel direction as a unit vector. revertex uses keV, mm and the true
    momentum.
    """
    ekin_kev = np.asarray(muons.energy, dtype=np.float64) * 1e3

    # |p| = sqrt(ekin * (ekin + 2 * m))
    p_mag = np.sqrt(ekin_kev * (ekin_kev + 2 * _MUON_MASS_KEV))

    direction = np.asarray(muons.direction, dtype=np.float64)
    position = np.asarray(muons.position, dtype=np.float64)

    return ak.Array(
        {
            "px": direction[:, 0] * p_mag,
            "py": direction[:, 1] * p_mag,
            "pz": direction[:, 2] * p_mag,
            "ekin": ekin_kev,
            "time": np.zeros(len(ekin_kev)),
            "g4_pid": np.asarray(muons.pdg, dtype=np.int64),
            "xloc": position[:, 0] * 10.0,
            "yloc": position[:, 1] * 10.0,
            "zloc": position[:, 2] * 10.0,
        }
    )
