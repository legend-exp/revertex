# Double-beta decay generator

This generator samples the two electrons of double-beta decay, for example the
two-neutrino mode (2νββ) of ⁷⁶Ge. The energies of the two electrons are sampled
from a 2D spectrum given in a file, and their directions from an approximation
of the angular correlation of the decay. The events are written in the
{ref}`remage kinematics format <remage:manual-input>`, with two electrons per
decay.

Optionally, decays can also emit a photon, with the energies sampled from a 3D
spectrum, see {ref}`Decays with a photon <double-beta-photon>`. Without this
option, decays have no photon and the energies follow the 2D spectrum only.

## Format of the input spectrum

The input is the 2D spectrum $d^2\Gamma/dT_1\,dT_2$ of the kinetic energies
$T_1$ and $T_2$ of the two electrons, tabulated on a grid. The format is that of
the `*_2ds.txt` files of Kotila and Iachello [^kotila2012], which can be
downloaded for many isotopes from
[nucleartheory.yale.edu](https://nucleartheory.yale.edu/double-beta-decay-phase-space-factors).
The file must follow these rules; the generator stops with an error otherwise
(see {func}`.utils.validate_2d_spectrum`).

1. It is a text file, optionally gzip compressed (`.txt.gz`). Lines starting
   with `#` are comments.
2. Each line has five columns, separated by spaces:
   `index_1  index_2  T_1  T_2  value`.
3. The indices are positive integers $k_1, k_2$, and the energies are $T_i =
   k_i\,\Delta T$. The step $\Delta T$ is the same for both electrons, so the
   grid is uniform and starts at $\Delta T$.
4. The energies are in MeV, unless another unit is given with `--eunit` (`eV`,
   `keV` or `MeV`).
5. `value` is the spectrum at that grid point, in arbitrary units. It must be a
   finite number and not negative, and at least one value must be positive.
6. Each pair $(k_1, k_2)$ appears at most once. Grid points that are not in the
   file, such as those with $T_1 + T_2$ above the Q-value, are zero.

For example, the first lines of a spectrum with $\Delta T = 1$ keV:

```text
    1     1  0.0010  0.0010   0.0000E+00
    1     2  0.0010  0.0020   0.4534E-19
    1     3  0.0010  0.0030   0.4726E-19
```

Grid point $k$ is the centre of the energy bin $[(k - \tfrac{1}{2})\,\Delta T,\
(k + \tfrac{1}{2})\,\Delta T]$. The generator draws a bin $(k_1, k_2)$ with
probability proportional to its value, then $T_1$ and $T_2$ uniformly within the
bin.

(double-beta-angular)=

## Angular correlation

The direction of the first electron is isotropic. The angle $\theta$ between the
two electrons follows the leading-order approximation for a $0^+ \to 0^+$ decay
[^doi1985]

$$
\frac{dN}{d\cos\theta} \propto 1 - \beta_1 \beta_2 \cos\theta ,
\qquad
\beta_i = \frac{\sqrt{T_i\,(T_i + 2 m_e)}}{T_i + m_e} ,
$$

where $\beta_i$ is the velocity of electron $i$ (in units of $c$) and $m_e$ the
electron mass. The electrons are therefore preferentially emitted back to back.

:::{warning}

This angular correlation is an approximation. The factor $\beta_1\beta_2$ uses
the same leading-order electron wave functions in the Coulomb field of the
nucleus as the usual Fermi function [^doi1985]. Exact Dirac wave functions with
screening make the correlation stronger: for ⁷⁶Ge by about 4 % at electron
energies of 500 keV, and by up to 15 % at energies near 50 keV and 1.5 MeV
[^kotila2012]. For some detectors the correlation may need to be updated to a
more exact one.

:::

(double-beta-photon)=

## Decays with a photon

In some models a real photon can also be emitted during the decay, for example
when the radiative corrections to the decay are included [^devries2026]. The
photon takes part of the decay energy and can deposit it away from the
electrons, so it changes the energy and the topology seen by a detector.

With `--with-photon`, the energies are sampled from a 3D spectrum of the two
electron energies and the photon energy $E_\gamma$. Part of the decays then emit
a photon, as given by the spectrum. Each such decay has three particles: two
electrons and a photon. The other decays have two electrons. The generator does
not depend on the model used to compute the spectrum.

### Format of the 3D spectrum

The input is then the spectrum in $(T_1, T_2, E_\gamma)$, given as the number of
decays in each bin. The file must follow these rules; the generator stops with
an error otherwise (see {func}`.utils.validate_3d_spectrum`).

1. It is a text file, optionally gzip compressed (`.txt.gz`). Lines starting
   with `#` are comments.
2. Each line is one bin, a box in $(T_1, T_2, E_\gamma)$, with seven columns
   separated by spaces: `T1_lo  T1_hi  T2_lo  T2_hi  Eg_lo  Eg_hi  value`.
3. Each line gives all the edges of its bin, so the bins can have any size and
   do not need to lie on a grid. The electron edges satisfy $0 \le T_\mathrm{lo}
   < T_\mathrm{hi}$.
4. The photon bin `Eg_lo = Eg_hi = 0` holds the decays without a photon, or with
   a photon below a cut $k_c$ that is too soft to matter. Its energy is then
   carried by the neutrinos. The other photon bins have $0 <
   E_{\gamma,\mathrm{lo}} < E_{\gamma,\mathrm{hi}}$.
5. The energies are in MeV, unless another unit is given with `--eunit`.
6. `value` is the number of decays in the bin, in arbitrary units: only the
   ratios between bins matter. It must be a finite number and not negative, and
   at least one value must be positive. See
   {ref}`What the value means <double-beta-3d-value>`.
7. The bins should not overlap; this is not checked. Bins not in the file are
   zero.

For example, three lines of a file, with energies in keV and the value
normalised to the fraction of decays: a 1 keV bin without a photon near the
endpoint, and two bins with a photon:

```text
0 1 2001 2002 0 0 7.915798e-14
500 510 300 310 1 1.4678 1.768124e-07
500 510 300 310 20 30 1.714858e-07
```

The spectrum itself is not provided with revertex.

(double-beta-3d-value)=

### What the value means

The value of a bin is the decay rate integrated over the bin, not the rate per
unit energy at a point. For a bin with a photon,

$$
\mathrm{value} \propto
\int_{T_{1,\mathrm{lo}}}^{T_{1,\mathrm{hi}}} \int_{T_{2,\mathrm{lo}}}^{T_{2,\mathrm{hi}}}
\int_{E_{\gamma,\mathrm{lo}}}^{E_{\gamma,\mathrm{hi}}}
\frac{d^3\Gamma}{dT_1\,dT_2\,dE_\gamma}\,dE_\gamma\,dT_2\,dT_1 ,
$$

and for a bin without a photon (`Eg_lo = Eg_hi = 0`), the rate of decays without
a photon above $k_c$ integrated over $T_1$ and $T_2$. All bins share the same
factor, for example the fraction of all decays as in the example above.

The generator draws each bin with probability value / (sum of all values), and
does not multiply by the size of the bin. A larger bin must therefore have a
larger value for the same rate per unit energy. A spectrum given as a density,
such as the values at grid points of the 2D format, must first be multiplied by
the bin volume $\Delta T_1\,\Delta T_2\,\Delta E_\gamma$ (or $\Delta T_1\,\Delta
T_2$ for the bins without a photon). Otherwise bins of different sizes get the
wrong weights.

### Sampling

The generator draws a bin with probability proportional to its value, its share
of all decays. Within the bin, $T_1$, $T_2$ and $E_\gamma$ are uniform.

:::{warning}

The spectrum must be binned finely enough that it changes little within a bin,
otherwise the sampled spectrum is distorted. This matters most near the
endpoint, where the energy left for the neutrinos, $u = Q - T_1 - T_2 -
E_\gamma$, is small: the rate is proportional to $u^5$, and a bin wider than a
small fraction of $u$ distorts the spectrum and can give $T_1 + T_2 + E_\gamma >
Q$. Since each bin has its own size, fine bins can be used near the endpoint and
coarse bins elsewhere.

:::

The electron directions are sampled as in decays without a photon (see
{ref}`Angular correlation <double-beta-angular>`). The photon direction is
isotropic and independent of the electron directions.

:::{warning}

The angular correlation of the photon with the electrons is not included: the
photon is emitted preferentially close to the direction of one of the electrons
[^devries2026]. A change of the angle between the electrons due to the photon
emission is not included either. This matters only when the detector response
depends on the direction of the photon relative to the electrons.

:::

## Usage

### Command line

```console
> revertex --seed 42 double-beta-kin \
    --input-file 76Ge_2ds.txt \
    --n-events 1000000 \
    --out-file 76Ge_2vbb.lh5
```

| option               | default | description                                          |
| -------------------- | ------- | ---------------------------------------------------- |
| `--input-file`, `-i` | —       | text file with the 2D spectrum                       |
| `--eunit`, `-e`      | `MeV`   | unit of the energies in the file: `eV`, `keV`, `MeV` |
| `--n-events`, `-n`   | —       | number of decays                                     |
| `--out-file`, `-o`   | —       | output LH5 file                                      |
| `--with-photon`      | off     | 3D spectrum, decays can emit a photon                |

The seed is the global option `--seed`, given before `double-beta-kin`.

With a photon, for a 3D spectrum in keV:

```console
> revertex --seed 42 double-beta-kin \
    --input-file 76Ge_3d.txt.gz --eunit keV \
    --with-photon \
    --n-events 1000000 \
    --out-file 76Ge_2vbb_photon.lh5
```

### Python

```python
from revertex import utils
from revertex.generators import double_beta

# write to a file, in chunks
double_beta.save_double_beta_kinematics(
    1_000_000, "76Ge_2ds.txt", "76Ge_2vbb.lh5", seed=42
)

# or get the decays as an awkward array
spectrum = utils.read_input_2d_spectrum("76Ge_2ds.txt")
events = double_beta.generate_double_beta_kinematics(10_000, spectrum=spectrum, seed=1)

# with a photon, from a 3D spectrum in keV
double_beta.save_double_beta_kinematics(
    1_000_000,
    "76Ge_3d.txt.gz",
    "76Ge_2vbb_photon.lh5",
    seed=42,
    eunit="keV",
    with_photon=True,
)
```

[^kotila2012]:
    J. Kotila and F. Iachello, Phys. Rev. C 85, 034316 (2012),
    [arXiv:1209.5722](https://arxiv.org/abs/1209.5722).

[^doi1985]:
    M. Doi, T. Kotani and E. Takasugi, Prog. Theor. Phys. Suppl. 83, 1 (1985).

[^devries2026]:
    J. de Vries, E. Mereghetti, S. Sandner and S. el Morabit, "Radiative
    corrections to double-β decay and their impact on experimental analyses",
    [arXiv:2610.28742](https://arxiv.org/abs/2610.28742).
