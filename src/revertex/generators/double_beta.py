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

# accept-reject for the photon direction: grid of directions used to find the
# maximum of the distribution, and the factor applied to that maximum
_N_GRID_COS, _N_GRID_PHI = 61, 49
_SAFETY = 1.2

# default chunk size (events per write)
_CHUNK_SIZE = 1_000_000


def save_double_beta_kinematics(
    n_gen: int,
    in_file: str,
    out_file: str,
    *,
    seed: int | None = None,
    eunit: str = "MeV",
    radiative: bool = False,
    q_value: float | None = None,
) -> None:
    """Save the two electrons of double-beta decays to a file.

    The electron energies are sampled from the 2D spectrum in `in_file`, see
    :func:`.utils.read_input_2d_spectrum` for the format. With `radiative`,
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
    radiative
        if true, `in_file` is a spectrum with the photon energy (radiative
        corrections). Default false.
    q_value
        the Q-value of the decay, needed if and only if `radiative` is true.
    """
    if radiative != (q_value is not None):
        msg = "q_value must be given if and only if radiative is true"
        raise ValueError(msg)

    if radiative:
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
        if radiative:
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
    r"""Generate double-beta decays with radiative corrections: two electrons and a photon.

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
    3. For decays with a photon, the photon direction is sampled from
       :func:`photon_angular_distribution` by
       :func:`sample_photon_direction`.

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

    # photon direction in the frame with electron 1 along +z and electron 2 in the
    # xz plane, then turned by the azimuth of electron 2 and rotated like it
    has_photon = eg > 0
    dirg = np.zeros((size, 3))
    if np.any(has_photon):
        sel = has_photon
        local = sample_photon_direction(
            t1[sel], t2[sel], cos_theta[sel], eg[sel], seed=rng
        )
        c, s = np.cos(phi[sel]), np.sin(phi[sel])
        local = np.column_stack(
            (
                c * local[:, 0] - s * local[:, 1],
                s * local[:, 0] + c * local[:, 1],
                local[:, 2],
            )
        )
        dirg[sel] = rotate_to_axis(local, dir1[sel])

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


def photon_angular_distribution(
    t1: ArrayLike,
    t2: ArrayLike,
    cos12: ArrayLike,
    eg: ArrayLike,
    cos_theta: ArrayLike,
    phi: ArrayLike,
) -> NDArray:
    r"""Angular distribution of the photon radiated in double-beta decay, up to a constant factor.

    Eqs. 90-93 of de Vries et al., arXiv:2610.28742, at leading order in the
    inverse excitation energy of the intermediate nucleus. The photon
    direction :math:`\hat n` is given in the frame with electron 1 along
    :math:`+z` and electron 2 in the :math:`xz` plane (:math:`x > 0`), by its
    polar angle :math:`\theta` and azimuth :math:`\phi`. With
    :math:`a_i = 1 - \vec\beta_i \cdot \hat n` and
    :math:`A_0 = 1 - \vec\beta_1 \cdot \vec\beta_2`,

    .. math::

        g(\hat n) = 2 \left[ A_0 F + \frac{E_\gamma G}{E_1 E_2}
            + \frac{E_\gamma^2 H}{(E_1 E_2)^2} \right],

    .. math::

        F &= \frac{4}{a_1} + \frac{4}{a_2} - 4 - \frac{m_e^2}{E_1^2 a_1^2}
             - \frac{m_e^2}{E_2^2 a_2^2} - \frac{2 A_0}{a_1 a_2}, \\
        G &= m_e^2 \left( \frac{1}{E_1 a_1} + \frac{1}{E_2 a_2}
             - \frac{E_1 a_1}{E_2^2 a_2^2} - \frac{E_2 a_2}{E_1^2 a_1^2} \right)
             + 2 \left( \frac{E_1 a_1}{a_2} + \frac{E_2 a_2}{a_1} - E_1 - E_2 \right), \\
        H &= \frac{(E_1 a_1 - E_2 a_2)^2}{a_1 a_2},

    with :math:`E_i` the total energy of electron :math:`i`. The distribution
    peaks close to the direction of each electron.

    Parameters
    ----------
    t1, t2
        kinetic energies of the electrons, in keV.
    cos12
        cosine of the angle between the electrons.
    eg
        photon energy, in keV.
    cos_theta, phi
        direction of the photon in the frame described above.
    """
    t1, t2, cos12, eg = (np.asarray(x, dtype=float) for x in (t1, t2, cos12, eg))
    cos_theta, phi = np.asarray(cos_theta, dtype=float), np.asarray(phi, dtype=float)

    e1, e2 = t1 + _ME, t2 + _ME
    b1, b2 = electron_beta(t1), electron_beta(t2)
    sin_theta = np.sqrt(np.clip(1 - cos_theta**2, 0, None))
    sin12 = np.sqrt(np.clip(1 - cos12**2, 0, None))

    a0 = 1 - b1 * b2 * cos12
    a1 = 1 - b1 * cos_theta
    a2 = 1 - b2 * (cos12 * cos_theta + sin12 * sin_theta * np.cos(phi))

    f = (
        4 / a1
        + 4 / a2
        - 4
        - _ME**2 / (e1**2 * a1**2)
        - _ME**2 / (e2**2 * a2**2)
        - 2 * a0 / (a1 * a2)
    )
    g = _ME**2 * (
        1 / (e1 * a1)
        + 1 / (e2 * a2)
        - e1 * a1 / (e2**2 * a2**2)
        - e2 * a2 / (e1**2 * a1**2)
    ) + 2 * (e1 * a1 / a2 + e2 * a2 / a1 - e1 - e2)
    h = (e1 * a1 - e2 * a2) ** 2 / (a1 * a2)

    return 2 * (a0 * f + eg * g / (e1 * e2) + eg**2 * h / (e1 * e2) ** 2)


def sample_photon_direction(
    t1: ArrayLike,
    t2: ArrayLike,
    cos12: ArrayLike,
    eg: ArrayLike,
    seed: int | np.random.Generator | None = None,
) -> NDArray:
    r"""Sample photon directions from :func:`photon_angular_distribution`.

    Uses accept-reject with a proposal that is one third isotropic and one
    third peaked along each electron, as
    :math:`(1 - \beta_i^2) / (2 a_i^2)` in :math:`\cos` of the angle to
    electron :math:`i`. The bound of the ratio of the distribution to the
    proposal is its maximum over a grid of directions times 1.2, per decay. A
    warning is logged if a sampled ratio exceeds the bound.

    Parameters
    ----------
    t1, t2
        kinetic energies of the electrons, in keV.
    cos12
        cosine of the angle between the electrons.
    eg
        photon energy, in keV.
    seed
        random seed or random number generator.

    Returns
    -------
    Unit vectors with shape `(n, 3)` in the frame with electron 1 along +z and
    electron 2 in the xz plane.
    """
    rng = np.random.default_rng(seed)
    t1, t2, cos12, eg = (
        np.atleast_1d(np.asarray(x, dtype=float)) for x in (t1, t2, cos12, eg)
    )
    n = len(t1)
    b1, b2 = electron_beta(t1), electron_beta(t2)
    sin12 = np.sqrt(np.clip(1 - cos12**2, 0, None))

    def ratio(
        cos_t: NDArray, phi: NDArray, i: NDArray | slice = slice(None)
    ) -> NDArray:
        sin_t = np.sqrt(np.clip(1 - cos_t**2, 0, None))
        cos2 = cos12[i] * cos_t + sin12[i] * sin_t * np.cos(phi)
        proposal = (
            1
            + (1 - b1[i] ** 2) / (1 - b1[i] * cos_t) ** 2
            + (1 - b2[i] ** 2) / (1 - b2[i] * cos2) ** 2
        ) / 3
        g = photon_angular_distribution(t1[i], t2[i], cos12[i], eg[i], cos_t, phi)
        return g / proposal

    bound = np.zeros(n)
    for c in np.linspace(-1, 1, _N_GRID_COS):
        for p in np.linspace(0, 2 * np.pi, _N_GRID_PHI):
            bound = np.maximum(bound, ratio(np.full(n, c), np.full(n, p)))
    bound *= _SAFETY

    out = np.zeros((n, 3))
    todo = np.arange(n)
    n_over = 0
    while len(todo) > 0:
        m = len(todo)
        # which part of the proposal: 0 isotropic, 1 or 2 along that electron
        part = rng.integers(0, 3, size=m)
        beta = np.where(part == 1, b1[todo], b2[todo])
        cos_loc = np.where(
            part == 0, rng.uniform(-1, 1, size=m), _sample_cos_peaked(beta, rng)
        )
        sin_loc = np.sqrt(1 - cos_loc**2)
        phi_loc = rng.uniform(0, 2 * np.pi, size=m)
        v = np.column_stack(
            (sin_loc * np.cos(phi_loc), sin_loc * np.sin(phi_loc), cos_loc)
        )

        # peaks along electron 2: rotate about y by the angle between the electrons
        c, s = cos12[todo], sin12[todo]
        v2 = np.column_stack(
            (c * v[:, 0] + s * v[:, 2], v[:, 1], -s * v[:, 0] + c * v[:, 2])
        )
        v = np.where((part == 2)[:, None], v2, v)

        r = ratio(np.clip(v[:, 2], -1, 1), np.arctan2(v[:, 1], v[:, 0]), todo)
        n_over += np.sum(r > bound[todo])
        accept = rng.uniform(size=m) * bound[todo] < r
        out[todo[accept]] = v[accept]
        todo = todo[~accept]

    if n_over > 0:
        msg = f"photon direction: the accept-reject bound was exceeded {n_over} times"
        log.warning(msg)

    return out


def _sample_cos_peaked(beta: NDArray, rng: np.random.Generator) -> NDArray:
    r"""Sample :math:`\cos\theta` from :math:`(1 - \beta^2) / (2 (1 - \beta\cos\theta)^2)`."""
    v = 1 / (1 + beta) + 2 * beta * rng.uniform(size=len(beta)) / (1 - beta**2)
    return np.clip((1 - 1 / v) / beta, -1, 1)
