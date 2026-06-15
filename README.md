# EchoGen 2

EchoGen 2 is a stochaistic path tracer for acoustics. It supports both CPU and
GPU kernels for most stages of the calculation, and is fully multithreaded
wherever possible. This project stands on the theoretical foundational work
of WayVerb, a multi-featured acoustical renderer that is capable of volumetric,
geometric, and statistical acoustical simulation. My goal was to match some of
the characteristics of the WayVerb simulation using pure RT based simulation.

The goal of the project was twofold:

1. To prove the plausibility of the CascadeMap design, an innovation from the
WayVerb reference implementation.

2. To make the simulation as fast as possible, optimizing for consumer hardware
over enterprise hardware.

EchoGen 2 is the precursor to the `ga-sim` rewrite project with the same goal.
`ga-sim` expands on EchoGen 2 by rewriting the simulation to work with the BRAS
dataset from the Technical University of Berlin, as a way of empirically
defending the results of the simulation on known targets.

## Foundation

The simulation tracks energy over an arbitrary collection of paths traced around
the room from a point to another point. These paths track energy loss over air
and upon impact with surfaces. The simulation is run for multiple frequencies,
creating frequency-energy-time histograms.

Those histograms are then rendered into impulse responses by filtering a Poisson
noise signal by the energy histograms per frequency. EchoGen 2 uses 1-octave
frequency bands using publicly available material data and blueprints of
famous concert halls.

Impulse responses represent the echo of the shortest possible impulse with a
given signal sample rate. They are a key component of Convolution Reverb
effects, which simulates the echos of a chamber by convoluting an input signal
with the impulse response of that chamber.

## Innovations

Rays can be divided into 2 categories: specular and non-specular. Specular rays
reflect on exact angles, but diffuse rays yield probabilistic fields which must
be sampled. This is an exponentially growing problem, because each ray impact
must sample non-specular reflections, and those reflections will inevitably
impact somewhere else in the scene and reflect non-specularly.

EchoGen 2 explores the feasibility of a CascadeMap: a spatial cache where
non-specular reflections are calculated one depth at a time for specific cache
points along the surfaces of the scene, at arbitrary distances.

The cache allows rays to look up the closest non-specular diffusion pattern for
a nearby location, and interpolate time and energy offsets to approximate their
own impact diffusion pattern.

Moreover, this process is also possible when creating the CascadeMap itself, as
each cache point can calculate its first order reflections regularly, but later
orders can be calculated using the same lookup technique. This means the
CascadeMap can benefit from non-exponential complexity in its own calculation
as well as in aiding the primary simulation.

## Results

1. The CascadeMap accelerates diffuse non-specular computation passes by orders.

2. It brings the simulation closer to publicly known RT60s of famous concert
halls.

Further work will continue under `ga-sim`.

## References

WayVerb: https://reuk.github.io/wayverb/

## Future Work

`ga-sim`, the successor project, can be found here:
https://github.com/amirreiter/ga-sim
