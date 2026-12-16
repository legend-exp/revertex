# Underground muon generator (MUTE-Sampler)

[MUTE](https://github.com/wjwoodley/mute) calculates the underground muon flux
for a laboratory from the surface flux and the rock above it. It gives an
intensity per direction, an energy spectrum per slant depth and a total rate,
but not individual muons.
[MUTE-Sampler](https://github.com/MoritzNeuberger/MUTE-Sampler) draws single
muons from those distributions.

The _revertex_ interface sets the MUTE options, samples the muons in process,
and saves the result to an LH5 file following the
{ref}`remage vtx specification <remage:manual-input>`. It also writes the rate
and the live time, which turn a count in the simulation into a rate.

This generator is an alternative to {doc}`musun-gs <musun_gs>`. It needs no
container, and it works for any laboratory that MUTE has a mountain profile or a
depth for.

## Usage

### Command line

```console
$ revertex -s 42 mute-sample \
    --lab LNGS --overburden mountain --mountain lngs \
    --medium rock --density 2.72 \
    --volume sphere --radius 1000 --azimuth-offset 181 \
    --n-events 1000000 \
    --out-file lngs_muons.lh5
```

Every option is also a key of a YAML or JSON config file, written with
underscores instead of dashes. A flag overrides the file, so a scan over a seed
or a density is a loop in the shell and needs no edited file:

```yaml
# lngs.yaml
lab: LNGS
overburden: mountain
mountain: lngs
medium: rock
density: 2.72
volume: sphere
radius: 1000
azimuth_offset: 181
n_events: 1000000
out_file: lngs_muons.lh5
```

```console
$ revertex mute-sample lngs.yaml
$ revertex -s 7 mute-sample lngs.yaml --density 2.77
```

Full option reference:

```console
$ revertex mute-sample --help
```

### Options

| flag                  | meaning                                                              |
| --------------------- | -------------------------------------------------------------------- |
| `--lab`               | Name of the laboratory.                                              |
| `--overburden`        | Either `flat` or `mountain`.                                         |
| `--mountain`          | A mountain profile name or file. Required for a mountain overburden. |
| `--vertical-depth`    | In km.w.e., for a flat overburden.                                   |
| `--medium`            | The rock or water above the laboratory.                              |
| `--density`           | In g cm⁻³.                                                           |
| `--scale`             | Scale every slant depth. This is how a density uncertainty enters.   |
| `--model`             | `daemonflux` (default) or `mceq`.                                    |
| `--primary-model`     | `gsf`, `h3a`, `gst3`, … Only with `mceq`.                            |
| `--interaction-model` | `sibyll23c`, `qgsjetii04`, … Only with `mceq`.                       |
| `--atmosphere`        | `msis00` for seasonal variations, `corsika` otherwise.               |
| `--location`          | A name such as `USStd`, or `lat,lon` in degrees.                     |
| `--month`             | Only with the `msis00` atmosphere.                                   |
| `--volume`            | Shape of the sampling surface, `sphere` or `cuboid`.                 |
| `--radius`            | In cm, for a sphere.                                                 |
| `--dimensions x y z`  | In cm, for a cuboid.                                                 |
| `--azimuth-offset`    | In degrees, from the map azimuth to the one of the simulation.       |
| `--n-events`, `-n`    | The number of muons.                                                 |
| `--out-file`, `-o`    | Path to the output LH5 file.                                         |
| `--seed`, `-s`        | Seed of the random number generator. A global _revertex_ option.     |

`daemonflux` fixes the primary and the interaction model itself, so it refuses
`--primary-model`, `--interaction-model`, `--atmosphere` and `--month`. Pass
`--model mceq` to use those.

The seed is drawn at random when it is not given. It always reaches the output
file, so a run can be repeated afterwards.

## Geometry and coordinate system

Muons start on a closed surface around the detector and point inward. The
surface is a sphere of radius `--radius`, or a cuboid with the side lengths
`--dimensions`.

Origin : Positions are relative to the centre of the sampling surface.

Axes : The z axis points up.

Direction : The momentum vector points the way the muon travels, so its z
component is negative.

Azimuth : The azimuth is measured from the +x axis towards the +y axis. A muon
at azimuth 0 arrives from +x and travels towards −x.

Azimuth offset : `--azimuth-offset` is the angle added to the map azimuth to
give the azimuth of the simulation. It turns the mountain to face the right way.

:::{note}

The default azimuth offset is 0, which is almost certainly wrong for a real
geometry. Find the angle between the +x axis of the mountain map and the +x axis
of the simulation before a physics run.

:::

A sphere has the same projected area in every direction, so the sampled angles
are those of MUTE. A cuboid favours the directions that see a large face, so a
comparison to MUTE needs the sphere.

## Output format

The generator writes a single unified table to the LH5 file:

`vtx/kin` : Kinematic and position properties of each muon.

| field    | unit  | description                                     |
| -------- | ----- | ----------------------------------------------- |
| `ekin`   | keV   | kinetic energy                                  |
| `px`     | keV/c | x-component of momentum                         |
| `py`     | keV/c | y-component of momentum                         |
| `pz`     | keV/c | z-component of momentum                         |
| `time`   | ns    | always 0                                        |
| `g4_pid` | —     | PDG code: −13 (μ⁺) or 13 (μ⁻)                   |
| `n_part` | —     | always 1 (one muon per primary)                 |
| `xloc`   | mm    | x-coordinate of start point on sampling surface |
| `yloc`   | mm    | y-coordinate of start point on sampling surface |
| `zloc`   | mm    | z-coordinate of start point on sampling surface |

`misc` : Struct of scalars that normalise the file.

| field           | unit | description                                       |
| --------------- | ---- | ------------------------------------------------- |
| `normalisation` | s⁻¹  | rate of muons through the sampling surface        |
| `live_time`     | s    | time the sampled muons stand for                  |
| `seed`          | —    | seed of the random number generator that was used |

## Rate and live time

`normalisation` is the integral of the underground intensity times the projected
area of the sampling surface, over the solid angle. The area cancels, so a rate
is left.

`live_time` is the number of muons divided by `normalisation`. Divide a count in
the simulation by it to get a rate. At LNGS, with a 10 m sphere and daemonflux,
the rate is 0.1023 s⁻¹, so one million muons stand for 9.77 × 10⁶ s, about 113
days.

The `time` field is zero for every muon. Add a Poisson time structure afterwards
if the analysis needs one.

## Chunking and reproducibility

The generator samples all muons in one call, and writes one table. It does not
chunk, unlike the other _revertex_ generators. The MUTE flux calculation that
precedes the sampling is the expensive part, and a chunk loop would repeat it
for each chunk.

MUTE and MUTE-Sampler keep their options in module variables. Each call resets
both to their defaults first, so two calls in one Python process do not affect
each other, and an option that is left unset always means the MUTE default. The
reset also drops the flux tensor that MUTE caches. A scan in one process
therefore repeats the flux calculation for every point.

## API reference

```{eval-rst}
.. autofunction:: revertex.generators.mute_sampler.generate_mute_primaries
   :no-index:
```
