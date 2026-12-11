from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import colorlog
import hist
import numpy as np
import pyg4ometry.geant4 as pg4
import pygeomhpges
import pygeomtools
from pyg4ometry import geant4

from revertex import sampling

log = logging.getLogger(__name__)


def expand_regex(inputs: list, patterns: list) -> list:
    """Get a list of detectors from regex

    This matches any wildcars with * or ? in the patterns.

    Parameters
    ----------
    inputs
        list of input strings to find matches in.
    patterns
        list of patterns to search for.
    """
    regex_patterns = [
        re.compile(
            "^" + p.replace(".", r"\.").replace("*", ".*").replace("?", ".") + "$"
        )
        for p in patterns
    ]
    return [v for v in inputs if any(r.fullmatch(v) for r in regex_patterns)]


def read_input_beta_csv(path: str, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    """Reads a CSV file into numpy arrays.

    The file should have the following format:

        energy_1, phase_space_1
        energy_2, phase_space_2
        energy_3, phase_space_3

    Parameters
    ----------
    path
        filepath to the csv file.
    kwargs
        keyword arguments to pass to `np.genfromtxt`
    """
    return np.genfromtxt(path, **kwargs).T[0], np.genfromtxt(path, **kwargs).T[1]


def validate_2d_spectrum(data: np.ndarray) -> None:
    r"""Check that a table is a valid 2D spectrum of two particle energies.

    The format is that of the double-beta decay spectra of Kotila and Iachello
    (``*_2ds.txt`` at https://nucleartheory.yale.edu), one row per grid point::

        index_1  index_2  energy_1  energy_2  value

    The rules are:

    - There are five columns.
    - All numbers are finite.
    - The indices are positive integers :math:`k` and the energies are
      :math:`k \, \Delta E`, with the same step :math:`\Delta E > 0` for both
      particles. The grid is therefore uniform and starts at :math:`\Delta E`.
    - The values are not negative, and at least one is positive. They are the
      spectrum at the grid point, in arbitrary units.
    - Each pair of indices appears at most once.

    Parameters
    ----------
    data
        the table, with one row per grid point.

    Raises
    ------
    ValueError
        if a rule is broken, with a message that names the rule.
    """
    if data.ndim != 2 or data.shape[1] != 5:
        msg = f"the spectrum must have 5 columns, not {data.shape[-1]}"
        raise ValueError(msg)

    if not np.all(np.isfinite(data)):
        msg = "the spectrum contains numbers that are not finite"
        raise ValueError(msg)

    index = data[:, :2]
    if np.any(index < 1) or np.any(index != np.round(index)):
        msg = "the indices must be positive integers"
        raise ValueError(msg)

    # the grid step, from the first point, then check all energies against it.
    # The tolerance allows for the rounding of the energies in the file.
    energy = data[:, 2:4]
    step = energy[0, 0] / index[0, 0]
    if step <= 0 or not np.allclose(energy, index * step, rtol=0, atol=1e-3 * step):
        msg = (
            "the energies must be index * step, on one uniform grid for both particles"
        )
        raise ValueError(msg)

    value = data[:, 4]
    if np.any(value < 0):
        msg = "the spectrum has negative values"
        raise ValueError(msg)
    if not np.any(value > 0):
        msg = "the spectrum has no positive values"
        raise ValueError(msg)

    index = index.astype(np.int64)
    n_max = index.max()
    if len(np.unique((index[:, 0] - 1) * n_max + index[:, 1] - 1)) != len(index):
        msg = "some pairs of indices appear more than once"
        raise ValueError(msg)


def read_input_2d_spectrum(path: str, *, eunit: str = "MeV") -> hist.Hist:
    r"""Read a 2D spectrum of two particle energies into a histogram.

    The file is a text file, optionally gzip compressed (``.gz``), in the
    format checked by :func:`validate_2d_spectrum`. Lines starting with ``#``
    are comments.

    Grid point :math:`k` becomes the centre of the histogram bin
    :math:`[(k - 1/2)\,\Delta E, (k + 1/2)\,\Delta E]`, for both axes. Grid
    points missing from the file, for example above the endpoint, are zero.

    Parameters
    ----------
    path
        path to the text file.
    eunit
        the unit of the energies in the file: `eV`, `keV` or `MeV`. The
        histogram is in keV.
    """
    factors = {"eV": 1e-3, "keV": 1.0, "MeV": 1e3}
    if eunit not in factors:
        msg = f"Only eunits eV, keV or MeV are supported not {eunit}"
        raise ValueError(msg)

    data = np.loadtxt(path, ndmin=2)
    try:
        validate_2d_spectrum(data)
    except ValueError as e:
        msg = f"{path}: {e}"
        raise ValueError(msg) from e

    index = data[:, :2].astype(np.int64)
    step = data[0, 2] / data[0, 0] * factors[eunit]
    n_bins = index.max()

    histo = hist.Hist(
        hist.axis.Regular(n_bins, 0.5 * step, (n_bins + 0.5) * step),
        hist.axis.Regular(n_bins, 0.5 * step, (n_bins + 0.5) * step),
    )
    histo.view()[index[:, 0] - 1, index[:, 1] - 1] = data[:, 4]

    return histo


def validate_3d_spectrum(data: np.ndarray) -> None:
    r"""Check that a table is a valid spectrum of two electron energies and a photon energy.

    One row per bin, a box in :math:`(T_1, T_2, E_\gamma)`::

        T1_lo  T1_hi  T2_lo  T2_hi  Eg_lo  Eg_hi  value

    Each row gives all its edges, so the bins can have any size and do not
    need to lie on a grid. The rules are:

    - There are seven columns.
    - All numbers are finite.
    - The electron edges satisfy :math:`0 \le T_\mathrm{lo} < T_\mathrm{hi}`.
    - A photon bin is either ``Eg_lo = Eg_hi = 0``, the decays without a photon,
      or has :math:`0 < E_{\gamma,\mathrm{lo}} < E_{\gamma,\mathrm{hi}}`.
    - The values are not negative, and at least one is positive. They are the
      number of decays in the bin, in arbitrary units: the rate integrated over
      the bin, not a density. Bins of different sizes are compared by their
      values only.
    - No two bins overlap. Bins may touch, and a bin without a photon never
      overlaps a bin with a photon. See :func:`_boxes_overlap`.

    Parameters
    ----------
    data
        the table, with one row per bin.

    Raises
    ------
    ValueError
        if a rule is broken, with a message that names the rule.
    """
    if data.ndim != 2 or data.shape[1] != 7:
        msg = f"the spectrum must have 7 columns, not {data.shape[-1]}"
        raise ValueError(msg)

    if not np.all(np.isfinite(data)):
        msg = "the spectrum contains numbers that are not finite"
        raise ValueError(msg)

    t_lo, t_hi = data[:, [0, 2]], data[:, [1, 3]]
    if np.any(t_lo < 0) or np.any(t_hi <= t_lo):
        msg = "the electron bins must have 0 <= T_lo < T_hi"
        raise ValueError(msg)

    eg_lo, eg_hi = data[:, 4], data[:, 5]
    no_photon = (eg_lo == 0) & (eg_hi == 0)
    if np.any(~no_photon & ~((eg_lo > 0) & (eg_hi > eg_lo))):
        msg = "a photon bin must be 0 0 (no photon) or have 0 < Eg_lo < Eg_hi"
        raise ValueError(msg)

    value = data[:, 6]
    if np.any(value < 0):
        msg = "the spectrum has negative values"
        raise ValueError(msg)
    if not np.any(value > 0):
        msg = "the spectrum has no positive values"
        raise ValueError(msg)

    # the bins without a photon get the photon interval [-1, 0], below all others
    eg_lo = np.where(no_photon, -1.0, eg_lo)
    lo = np.column_stack([eg_lo, data[:, 0], data[:, 2]])
    hi = np.column_stack([eg_hi, data[:, 1], data[:, 3]])
    if _boxes_overlap(lo, hi):
        msg = "some bins overlap"
        raise ValueError(msg)


def _boxes_overlap(lo: np.ndarray, hi: np.ndarray) -> bool:
    r"""Check whether any two boxes overlap.

    Box :math:`i` covers :math:`[\mathrm{lo}_{ik}, \mathrm{hi}_{ik}]` in each
    dimension :math:`k`, with :math:`\mathrm{lo}_{ik} < \mathrm{hi}_{ik}`. Two
    boxes overlap if they share a volume larger than zero; boxes that only touch
    do not overlap.

    The boxes are cut, one dimension at a time except the last, into strips at
    the edges of the boxes in the same strip of the previous dimensions. Within
    a final strip the boxes are intervals in the last dimension: sorted by their
    lower edge, two boxes overlap if and only if some interval starts before the
    previous one ends. The time grows with the number of strips each box is cut
    into, which is small for spectra with a regular binning.

    Parameters
    ----------
    lo, hi
        arrays with shape `(n, d)` of the lower and upper edges.
    """
    row = np.arange(len(lo))
    strip = np.zeros(len(lo), dtype=np.int64)

    for k in range(lo.shape[1] - 1):
        edge_lo, edge_hi = lo[row, k], hi[row, k]

        # edges in each strip, as integer keys: strip * n_values + rank of the edge
        values, rank = np.unique(
            np.concatenate([edge_lo, edge_hi]), return_inverse=True
        )
        n_val = len(values)
        rank_lo, rank_hi = rank[: len(row)], rank[len(row) :]
        keys = np.unique(
            np.concatenate([strip * n_val + rank_lo, strip * n_val + rank_hi])
        )

        # the new strips of each box: from its lower to its upper edge
        first = np.searchsorted(keys, strip * n_val + rank_lo)
        n_cut = np.searchsorted(keys, strip * n_val + rank_hi) - first
        start = np.repeat(np.cumsum(n_cut) - n_cut, n_cut)
        strip = np.repeat(first, n_cut) + np.arange(n_cut.sum()) - start
        row = np.repeat(row, n_cut)

    edge_lo, edge_hi = lo[row, -1], hi[row, -1]
    order = np.lexsort((edge_lo, strip))
    strip, edge_lo, edge_hi = strip[order], edge_lo[order], edge_hi[order]

    return bool(np.any((strip[1:] == strip[:-1]) & (edge_lo[1:] < edge_hi[:-1])))


@dataclass(frozen=True)
class Spectrum3D:
    r"""Spectrum of two electron energies and a photon energy, energies in keV.

    One entry per bin with a positive value. A photon bin with ``eg_hi = 0``
    holds the decays without a photon.
    """

    t1_lo: np.ndarray
    """lower edge of the bin in :math:`T_1`."""
    t1_hi: np.ndarray
    """upper edge of the bin in :math:`T_1`."""
    t2_lo: np.ndarray
    """lower edge of the bin in :math:`T_2`."""
    t2_hi: np.ndarray
    """upper edge of the bin in :math:`T_2`."""
    eg_lo: np.ndarray
    r"""lower edge of the bin in :math:`E_\gamma`."""
    eg_hi: np.ndarray
    r"""upper edge of the bin in :math:`E_\gamma`."""
    value: np.ndarray
    """number of decays in the bin (the rate integrated over the bin, not a density), in arbitrary units."""


def read_input_3d_spectrum(path: str, *, eunit: str = "MeV") -> Spectrum3D:
    r"""Read a spectrum of two electron energies and a photon energy.

    The file is a text file, optionally gzip compressed (``.gz``), in the
    format checked by :func:`validate_3d_spectrum`. Lines starting with ``#``
    are comments. Bins with value zero are dropped.

    Parameters
    ----------
    path
        path to the text file.
    eunit
        the unit of the energies in the file: `eV`, `keV` or `MeV`. The
        returned spectrum is in keV.
    """
    factors = {"eV": 1e-3, "keV": 1.0, "MeV": 1e3}
    if eunit not in factors:
        msg = f"Only eunits eV, keV or MeV are supported not {eunit}"
        raise ValueError(msg)

    data = np.loadtxt(path, ndmin=2)
    try:
        validate_3d_spectrum(data)
    except ValueError as e:
        msg = f"{path}: {e}"
        raise ValueError(msg) from e

    data = data[data[:, 6] > 0]
    energy = data[:, :6] * factors[eunit]

    return Spectrum3D(*energy.T, value=data[:, 6])


def find_mother_physical_volumes(
    pv: geant4.PhysicalVolume, registry: geant4.Registry
) -> list[geant4.PhysicalVolume]:
    """Find the mother physical volumes."""
    mothers = []

    for other_pv in registry.physicalVolumeDict.values():
        lv = other_pv.logicalVolume

        if pv in lv.daughterVolumes:
            mothers.append(other_pv)

    return mothers


def _get_position(pv_name: str, reg: geant4.Registry) -> list:
    """Get the global position of a physical volume from the GDML"""

    pv = reg.physicalVolumeDict[pv_name]
    local_pos = pv.position

    n_mothers = 1

    while n_mothers > 0:
        mothers = find_mother_physical_volumes(pv, reg)
        n_mothers = len(mothers)

        if len(mothers) > 1:
            msg = "Only support finding global position if every volume is only placed once."
            raise RuntimeError(msg)
        if len(mothers) == 1:
            if mothers[0].rotation.eval() != [0, 0, 0]:
                msg = "Only support finding global position without rotations"
                raise RuntimeError(msg)

            local_pos += mothers[0].position

            pv = mothers[0]

    return local_pos.eval()


def get_hpges(
    reg: pg4.geant4.registry, detectors: str | list[str]
) -> tuple[dict, dict]:
    """Extract the objects for each HPGe detector in `reg` and in the list of `detectors`"""

    phy_vol_dict = reg.physicalVolumeDict
    det_list = expand_regex(list(phy_vol_dict.keys()), list(detectors))

    hpges = {
        name: pygeomhpges.make_hpge(
            pygeomtools.get_sensvol_metadata(reg, name), registry=None
        )
        for name in det_list
    }

    pos = {name: _get_position(name, reg) for name in det_list}

    return hpges, pos


def get_surface_indices(hpge: pygeomhpges.base.HPGe, surface_type: str | None) -> tuple:
    """Get which surface index corresponds to the desired surface type"""

    surf = np.array(hpge.surfaces)
    return (
        np.where(surf == surface_type)[0]
        if (surface_type is not None)
        else np.arange(len(hpge.surfaces))
    )


def get_surface_weights(hpges: dict, surface_type: str | None) -> list:
    """Get a weighting for each hpge in the `hpges` based on surface area
    for a given `surface_type`
    """

    # index of the surfaces per detector
    surf_ids_tot = [
        np.array(hpge.surfaces) == surface_type
        if surface_type is not None
        else np.arange(len(hpge.surfaces))
        for name, hpge in hpges.items()
    ]

    # total surface area per detector
    surf_tot = [
        np.sum(hpge.surface_area(surf_ids).magnitude)
        for (name, hpge), surf_ids in zip(hpges.items(), surf_ids_tot, strict=True)
    ]

    return surf_tot / np.sum(surf_tot)


def get_borehole_volume(hpge: pygeomhpges.HPGe, size=1000000):
    """Estimate the borehole volume (with MC)"""

    r, z = hpge.get_profile()
    height = max(z)
    radius = max(r)

    points = sampling.sample_cylinder(
        r_range=(0, radius), z_range=(0, height), seed=None, size=size
    )
    vol = np.pi * radius**2 * height

    is_good = len(points[hpge.is_inside_borehole(points)])

    return (is_good / size) * vol


def get_borehole_weights(hpges: dict) -> list:
    """Get a weighting for each hpge in the `hpges` based on borehole volume"""

    vol_tot = [get_borehole_volume(hpge, size=int(1e6)) for _, hpge in hpges.items()]

    return vol_tot / np.sum(vol_tot)


def setup_log(level: int | None = None) -> None:
    """Setup a colored logger for this package.

    Parameters
    ----------
    level
        initial log level, or ``None`` to use the default.
    """
    fmt = "%(log_color)s%(name)s [%(levelname)s]"
    fmt += " %(message)s"

    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(fmt))

    logger = logging.getLogger("revertex")
    logger.addHandler(handler)

    if level is not None:
        logger.setLevel(level)


def collect_isotopes(
    component,
    scale: float,
    isotopes: dict[int, float],
    nist_registry,
    nist_element_z_to_name: dict[int, str],
    pyg4,
    *,
    normalize_output: bool = True,
    _is_recursive_call: bool = False,
) -> None:
    """Recursively collect isotopes and their atomic fractions for a given material component.

    This function handles components defined as isotopes, elements, or compounds in pyg4ometry.
    For isotopes, it directly adds the ZAID and atomic fraction to the `isotopes` dictionary (used as pid in SaG4n).
    For elements, it looks up the natural isotope abundances using the NIST registry.
    For compounds, it recursively processes the sub-components.
    """

    def _to_float(value) -> float:
        if hasattr(value, "eval"):
            return float(value.eval())
        return float(value)

    def _resolve_component_reference(component, nist_registry):
        if isinstance(component, str):
            material_dict = getattr(nist_registry, "materialDict", None)
            if isinstance(material_dict, dict) and component in material_dict:
                return material_dict[component]
        return component

    def _component_atomic_weight(
        component,
        comp_value,
        comp_kind: str,
        nist_registry,
        nist_element_z_to_name: dict[int, str],
        pyg4,
    ) -> float:
        value = _to_float(comp_value)
        kind = comp_kind.lower()

        if kind == "massfraction":
            reference_mass = _component_reference_mass(
                component,
                nist_registry,
                nist_element_z_to_name,
                pyg4,
            )
            if reference_mass <= 0:
                msg = "Material component fractions are not valid."
                raise ValueError(msg)
            return value / reference_mass
        if kind in {"abundance", "natoms"}:
            return value
        msg = f"Unsupported material component definition kind '{comp_kind}'."
        raise ValueError(msg)

    def _component_reference_mass(
        component,
        nist_registry,
        nist_element_z_to_name: dict[int, str],
        pyg4,
    ) -> float:
        component = _resolve_component_reference(component, nist_registry)

        if component.__class__.__name__ == "Isotope":
            if hasattr(component, "a"):
                return _to_float(component.a)
            return _to_float(component.N)

        sub_components = getattr(component, "components", None)
        if not sub_components and hasattr(component, "Z"):
            z = round(_to_float(component.Z))
            nist_name = nist_element_z_to_name.get(z)
            if nist_name is None:
                msg = f"Cannot resolve natural isotope abundances for Z={z}."
                raise ValueError(msg)
            # Use a fresh registry to expand NIST element to isotopes.
            # We only need the isotope components, not to store the element.
            temp_registry = pyg4.geant4.Registry()
            nist_element = pyg4.geant4.nist_element_2geant4Element(
                nist_name, temp_registry
            )
            sub_components = nist_element.components

        if not sub_components and hasattr(component, "A"):
            return _to_float(component.A)

        if any(
            str(comp_kind).lower() == "massfraction"
            for _, _, comp_kind in sub_components
        ):
            msg = f"Cannot infer reference mass for component '{getattr(component, 'name', component)}' because it is defined by mass fractions."
            raise ValueError(msg)

        # For abundance/natoms this is the sum over atomic masses weighted by atom counts/fractions.
        return float(
            np.sum(
                [
                    _to_float(comp_value)
                    * _component_reference_mass(
                        sub_component,
                        nist_registry,
                        nist_element_z_to_name,
                        pyg4,
                    )
                    for sub_component, comp_value, _comp_kind in sub_components
                ]
            )
        )

    component = _resolve_component_reference(component, nist_registry)

    if component.__class__.__name__ == "Isotope":
        z = round(_to_float(component.Z))
        a = round(_to_float(component.N))
        zaid = z * 1000 + a
        isotopes[zaid] = isotopes.get(zaid, 0.0) + scale
        return

    sub_components = getattr(component, "components", None)
    if not sub_components and hasattr(component, "Z"):
        z = round(_to_float(component.Z))
        nist_name = nist_element_z_to_name.get(z)
        if nist_name is None:
            msg = f"Cannot resolve natural isotope abundances for Z={z}."
            raise ValueError(msg)
        # Use a fresh registry to expand NIST element to isotopes.
        # We only need the isotope components, not to store the element.
        temp_registry = pyg4.geant4.Registry()
        nist_element = pyg4.geant4.nist_element_2geant4Element(nist_name, temp_registry)
        sub_components = nist_element.components

    if not sub_components and hasattr(component, "Z") and hasattr(component, "A"):
        z = round(_to_float(component.Z))
        a = round(_to_float(component.A))
        zaid = z * 1000 + a
        isotopes[zaid] = isotopes.get(zaid, 0.0) + scale
        return

    if not sub_components:
        msg = f"Cannot expand material component '{getattr(component, 'name', component)}' into isotopes."
        raise ValueError(msg)

    comp_values = [
        _component_atomic_weight(
            sub_component,
            comp_value,
            comp_kind,
            nist_registry,
            nist_element_z_to_name,
            pyg4,
        )
        for sub_component, comp_value, comp_kind in sub_components
    ]
    total = float(np.sum(comp_values))
    if total <= 0:
        msg = "Material component fractions are not valid."
        raise ValueError(msg)

    for (sub_component, _comp_value, _comp_kind), weighted_value in zip(
        sub_components, comp_values, strict=True
    ):
        collect_isotopes(
            sub_component,
            scale * weighted_value / total,
            isotopes,
            nist_registry,
            nist_element_z_to_name,
            pyg4,
            normalize_output=normalize_output,
            _is_recursive_call=True,
        )

    if normalize_output and not _is_recursive_call:
        total_atoms = float(np.sum(list(isotopes.values())))
        if total_atoms <= 0:
            msg = "Material component fractions are not valid."
            raise ValueError(msg)
        for zaid in list(isotopes.keys()):
            isotopes[zaid] = isotopes[zaid] / total_atoms
