# UtilsLite

```{image} images/main_icon.png
:alt: UtilsLite
:class: spl-logo dark-light
:align: center
:width: 200px
```

<p class="spl-tagline">
A collection of C++20 utilities for numerical and systems code.
</p>

**UtilsLite** collects the building blocks shared by the PINS libraries:
console output with colors and tables, timing, memory pools, thread pools,
string and formatting helpers, 2D geometry, polynomials and quaternions,
root finding, unconstrained, box-constrained and derivative-free
minimizers, nonlinear system solvers, automatic differentiation and a MATLAB
MEX helper layer. It ships vendored copies of {fmt}, Eigen, CLI11,
BS::thread_pool, rang and autodiff.

```cpp
#include "Utils_TicToc.hh"
#include <iostream>

Utils::TicToc tm;
tm.tic();
// ... work ...
tm.toc();
std::cout << "elapsed " << tm.elapsed_ms() << " ms\n";
```

## Explore the documentation

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} {octicon}`rocket;1.5em;sd-mr-1` Getting started
:link: usage
:link-type: doc

Build and install the library, use it from your own CMake project.
:::

:::{grid-item-card} {octicon}`code;1.5em;sd-mr-1` C++ API reference
:link: index_CPP
:link-type: doc

Every class and function of namespace `Utils`, generated from the header
comments, grouped by topic.
:::

:::{grid-item-card} {octicon}`law;1.5em;sd-mr-1` License & author
:link: LICENSE
:link-type: doc

BSD 2-clause license. Written by Enrico Bertolazzi, University of Trento.
:::

::::

## Build in one minute

::::{tab-set}

:::{tab-item} CMake
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build          # into lib/ when top level
```
:::

:::{tab-item} rake
```bash
rake build   # configure and build with CMake/Ninja
rake test    # build the tests and run CTest
rake doc     # build this documentation
```
:::

:::{tab-item} FetchContent
```cmake
include( FetchContent )
FetchContent_Declare(
  UtilsLite
  GIT_REPOSITORY https://github.com/ebertolazzi/UtilsLite.git
  GIT_TAG        main   # pin to a commit or tag for reproducible builds
)
FetchContent_MakeAvailable( UtilsLite )

target_link_libraries( my_target PRIVATE utils::UtilsLite_Static )
```
:::

::::

```{toctree}
:hidden:
:maxdepth: 2

Getting started <usage>
C++ API <index_CPP>
Author <author>
License <LICENSE>
```
