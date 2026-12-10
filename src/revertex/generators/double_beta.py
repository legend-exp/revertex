from __future__ import annotations

import logging

import awkward as ak
import hist
import lh5
import numpy as np
from numpy.typing import ArrayLike, NDArray

from revertex import utils
from revertex.core import _get_chunks, convert_output_kin
from revertex.sampling import rotate_to_axis, sample_histogram, sample_isotropic

log = logging.getLogger(__name__)

# electron rest mass in keV
_ME = 510.99895

# PDG codes of the electron and the photon
_PID_ELECTRON = 11
_PID_PHOTON = 22

# default chunk size (events per write)
_CHUNK_SIZE = 1_000_000


def save_double_beta_kinematics(
    n_gen: int,
    in_file: str,
    out_file: str,
    *,
    seed: int | None = None,
    eunit: str = "MeV",
    with_photon: bool = False,
    q_value: float | None = None,
) -> None:
    """Save the two electrons of double-beta decays to a file.

    The electron energies are sampled from the 2D spectrum in `in_file`, see
    :func:`.utils.read_input_2d_spectrum` for the format. With `with_photon`,
    `in_file` is instead a spectrum of the two electron energies and the energy
    of a radiated photon, see :func:`.utils.read_input_3d_spectrum`, and decays
    with a photon have three particles, see
    :func:`generate_double_beta_gamma_kinematics`.

    Parameters
    ----------
    n_gen
        number of decays to generate.
    in_file
        path to the text file with the 2D spectrum, can be gzip compressed.
    out_file
        path to the output file.
    seed
        random seed.
    eunit
        the unit of the energies in `in_file` and of `q_value`, default MeV.
    with_photon
        if true, `in_file` is a spectrum of the two electron energies and the
        photon energy, and decays can emit a photon. Default false.
    q_value
        the Q-value of the decay, needed if and only if `with_photon` is true.
    """
    if with_photon != (q_value is not None):
        msg = "q_value must be given if and only if with_photon is true"
        raise ValueError(msg)

    if with_photon:
        log.warning(
            "the photon direction is sampled isotropically, "
            "without its correlation with the electrons"
        )
        spectrum = utils.read_input_3d_spectrum(in_file, eunit=eunit)
        q_kev = q_value * {"eV": 1e-3, "keV": 1.0, "MeV": 1e3}[eunit]
        msg = f"Read 3D double-beta spectrum from {in_file}: {len(spectrum.value)} bins"
    else:
        spectrum = utils.read_input_2d_spectrum(in_file, eunit=eunit)
        msg = f"Read 2D double-beta spectrum from {in_file}: {spectrum}"
    log.info(msg)

    # one random number generator for all chunks, so that they are independent
    rng = np.random.default_rng(seed)

    for idx, chunk in enumerate(_get_chunks(n_gen, _CHUNK_SIZE)):
        if with_photon:
            kin_ak = generate_double_beta_gamma_kinematics(
                chunk, spectrum=spectrum, q_value=q_kev, seed=rng
            )
        else:
            kin_ak = generate_double_beta_kinematics(chunk, spectrum=spectrum, seed=rng)

        msg = f"Generated double-beta kinematics {kin_ak}"
        log.debug(msg)

        kin_lh5 = convert_output_kin(kin_ak, eunit="keV")

        mode = "of" if idx == 0 else "append"
        lh5.write(kin_lh5, "vtx/kin", out_file, wo_mode=mode)


def generate_double_beta_kinematics(
    size: int,
    *,
    spectrum: hist.Hist,
    seed: int | np.random.Generator | None = None,
) -> ak.Array:
    r"""Generate the two electrons of double-beta decays.

    The kinetic energies :math:`(T_1, T_2)` are sampled from `spectrum`. The
    direction of the first electron is isotropic. The angle :math:`\theta`
    between the two electrons follows

    .. math::

        \frac{dN}{d\cos\theta} \propto 1 - \beta_1 \beta_2 \cos\theta,

    with :math:`\beta_i` the velocity of electron :math:`i` (in units of
    :math:`c`), see :func:`sample_cos_theta`. The azimuth of the second electron
    around the first is uniform.

    Parameters
    ----------
    size
        number of decays to generate.
    spectrum
        2D histogram of :math:`(T_1, T_2)` in keV, for example from
        :func:`.utils.read_input_2d_spectrum`.
    seed
        random seed or random number generator.

    Returns
    -------
    An awkward array with two electrons per decay, energies in keV.
    """
    rng = np.random.default_rng(seed)

    t1, t2 = sample_histogram(spectrum, size, seed=rng)

    cos_theta = sample_cos_theta(-electron_beta(t1) * electron_beta(t2), seed=rng)
    sin_theta = np.sqrt(1 - cos_theta**2)
    phi = rng.uniform(low=0, high=2 * np.pi, size=size)

    dir1 = sample_isotropic(size, seed=rng)
    dir2 = rotate_to_axis(
        np.column_stack((sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta)),
        dir1,
    )

    directions = np.stack((dir1, dir2), axis=1)
    ekin = np.column_stack((t1, t2))

    return ak.Array(
        {
            "px": directions[..., 0],
            "py": directions[..., 1],
            "pz": directions[..., 2],
            "ekin": ekin,
            "time": np.zeros_like(ekin),
            "g4_pid": np.full(ekin.shape, _PID_ELECTRON, dtype=np.int64),
        }
    )


def electron_beta(ekin: ArrayLike) -> NDArray:
    """Velocity of an electron in units of c, for kinetic energy `ekin` in keV."""
    ekin = np.asarray(ekin, dtype=float)
    return np.sqrt(ekin * (ekin + 2 * _ME)) / (ekin + _ME)


def sample_cos_theta(
    a: ArrayLike, seed: int | np.random.Generator | None = None
) -> NDArray:
    r"""Sample :math:`\cos\theta` from :math:`dN/d\cos\theta \propto 1 + a\cos\theta`.

    Uses the inverse of the cumulative distribution,

    .. math::

        \cos\theta = \frac{-1 + \sqrt{(1 - a)^2 + 4 a u}}{a},

    with :math:`u` uniform in [0, 1], and :math:`\cos\theta = 2u - 1` for
    :math:`a = 0`.

    Parameters
    ----------
    a
        the coefficient, one value per sample, with :math:`|a| \le 1`.
    seed
        random seed or random number generator.
    """
    a = np.asarray(a, dtype=float)
    if np.any(np.abs(a) > 1):
        msg = "the coefficient a must be between -1 and 1"
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    u = rng.uniform(size=a.shape)

    # avoid the division by zero, the formula tends to 2u - 1 for a -> 0
    small = np.abs(a) < 1e-6
    a_safe = np.where(small, 1.0, a)
    cos_theta = (-1 + np.sqrt((1 - a_safe) ** 2 + 4 * a_safe * u)) / a_safe

    return np.clip(np.where(small, 2 * u - 1, cos_theta), -1, 1)


def generate_double_beta_gamma_kinematics(
    size: int,
    *,
    spectrum: utils.Spectrum3D,
    q_value: float,
    seed: int | np.random.Generator | None = None,
) -> ak.Array:
    r"""Generate double-beta decays with two electrons and, in some decays, a photon.

    For each decay:

    1. A bin :math:`(T_1, T_2, E_\gamma)` of `spectrum` is drawn with
       probability proportional to its value. Within the bin, :math:`T_1` and
       :math:`T_2` are uniform and :math:`E_\gamma` follows
       :math:`1/E_\gamma`, the shape of the soft photon spectrum. The
       energy left for the neutrinos, :math:`u = Q - T_1 - T_2 - E_\gamma`,
       enters the rate as :math:`u^5`. This factor changes quickly near the
       endpoint, so it is applied within the bin by accept-reject. This keeps
       the endpoint exact: :math:`T_1 + T_2 + E_\gamma \le Q`.
    2. The electron directions are sampled as in
       :func:`generate_double_beta_kinematics`.
    3. For decays with a photon, the photon direction is isotropic and
       independent of the electron directions.

    Decays in the bins without a photon have two particles, the others three.

    Parameters
    ----------
    size
        number of decays to generate.
    spectrum
        the 3D spectrum in keV, for example from
        :func:`.utils.read_input_3d_spectrum`.
    q_value
        the Q-value of the decay, in keV.
    seed
        random seed or random number generator.

    Returns
    -------
    An awkward array with two or three particles per decay (electron,
    electron, photon), energies in keV.
    """
    if np.any(spectrum.t1_lo + spectrum.t2_lo + spectrum.eg_lo >= q_value):
        msg = "the spectrum has bins above the Q-value"
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    t1, t2, eg = sample_energies_3d(size, spectrum=spectrum, q_value=q_value, seed=rng)

    cos_theta = sample_cos_theta(-electron_beta(t1) * electron_beta(t2), seed=rng)
    sin_theta = np.sqrt(1 - cos_theta**2)
    phi = rng.uniform(low=0, high=2 * np.pi, size=size)
    dir1 = sample_isotropic(size, seed=rng)
    dir2 = rotate_to_axis(
        np.column_stack((sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta)),
        dir1,
    )

    # the photon direction is isotropic, independent of the electrons
    has_photon = eg > 0
    dirg = np.zeros((size, 3))
    dirg[has_photon] = sample_isotropic(int(np.sum(has_photon)), seed=rng)

    # particles of all decays in order, two or three per decay
    n_part = np.where(has_photon, 3, 2)
    directions = np.stack((dir1, dir2, dirg), axis=1)
    ekin = np.column_stack((t1, t2, eg))
    pid = np.tile([_PID_ELECTRON, _PID_ELECTRON, _PID_PHOTON], (size, 1))
    keep = np.arange(3)[None, :] < n_part[:, None]

    def per_decay(values: NDArray) -> ak.Array:
        return ak.unflatten(values[keep], n_part)

    return ak.Array(
        {
            "px": per_decay(directions[..., 0]),
            "py": per_decay(directions[..., 1]),
            "pz": per_decay(directions[..., 2]),
            "ekin": per_decay(ekin),
            "time": per_decay(np.zeros_like(ekin)),
            "g4_pid": per_decay(pid.astype(np.int64)),
        }
    )


def sample_energies_3d(
    size: int,
    *,
    spectrum: utils.Spectrum3D,
    q_value: float,
    seed: int | np.random.Generator | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    r"""Sample :math:`(T_1, T_2, E_\gamma)` from a 3D spectrum, see
    :func:`generate_double_beta_gamma_kinematics`.

    Parameters
    ----------
    size
        number of samples.
    spectrum
        the 3D spectrum in keV.
    q_value
        the Q-value of the decay, in keV.
    seed
        random seed or random number generator.

    Returns
    -------
    The kinetic energies of the two electrons and the photon energy, in keV.
    The photon energy is zero for the decays without a photon.
    """
    rng = np.random.default_rng(seed)

    prob = spectrum.value / spectrum.value.sum()
    idx = rng.choice(len(prob), size=size, p=prob)
    t1_lo, t2_lo = spectrum.t1_lo[idx], spectrum.t2_lo[idx]
    eg_lo, eg_hi = spectrum.eg_lo[idx], spectrum.eg_hi[idx]
    has_photon = eg_hi > 0
    # largest energy for the neutrinos within the bin
    u_max = q_value - t1_lo - t2_lo - eg_lo

    t1, t2, eg = np.zeros(size), np.zeros(size), np.zeros(size)
    todo = np.arange(size)
    while len(todo) > 0:
        t1[todo] = t1_lo[todo] + spectrum.step * rng.uniform(size=len(todo))
        t2[todo] = t2_lo[todo] + spectrum.step * rng.uniform(size=len(todo))
        lo = np.where(has_photon[todo], eg_lo[todo], 1.0)
        hi = np.where(has_photon[todo], eg_hi[todo], 1.0)
        u = rng.uniform(size=len(todo))
        eg[todo] = np.where(has_photon[todo], lo * (hi / lo) ** u, 0.0)

        u_nu = q_value - t1[todo] - t2[todo] - eg[todo]
        accept = rng.uniform(size=len(todo)) < np.clip(u_nu / u_max[todo], 0, 1) ** 5
        todo = todo[~accept]

    return t1, t2, eg
