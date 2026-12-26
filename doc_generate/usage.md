# Getting started

`UtilsLite` is a collection of C++20 utilities for numerical and systems
code, built with plain CMake.

- [GitHub repository](https://github.com/ebertolazzi/UtilsLite)

## Build, test and install

Requires **CMake** and a **C++20** compiler (Clang, GCC or MSVC). Ninja is
recommended, but any generator works.

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The same steps are wrapped by `rake build`, `rake test` and `rake doc`.

To build and run the tests:

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUTILS_ENABLE_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

When configured as the top-level project the default install prefix is the
repository root; `cmake --install build` writes

- headers: `lib/include`
- libraries: `lib/lib`
- executables: `lib/bin`

On Unix-like systems the build also creates platform-specific library
aliases as symbolic links (for example `libUtilsLite_osx_static.a` on macOS).

### Main CMake options

| Option | Default | Meaning |
|--------|---------|---------|
| `UTILS_BUILD_SHARED` | `OFF` | also build the shared library `utils::UtilsLite` |
| `UTILS_ENABLE_TESTS` | top level | build the tests in `src_tests/` |
| `UTILS_INSTALL_LOCAL` | top level | enable the install rules |
| `UTILS_ENABLE_LTO` | `OFF` | interprocedural optimization |
| `UTILS_UPDATE_3RDPARTY` | `OFF` | regenerate the vendored headers in `src/Utils/3rd` |
| `UTILS_ALLOW_NETWORK_FETCH` | `OFF` | allow downloads when refreshing the vendored headers |

## Third-party dependencies

At configure time UtilsLite first looks for sibling checkouts (`../eigen`,
`../CLI11`, `../fmt`, `../BS_thread_pool`, `../autodiff`) and only falls
back to `FetchContent` if they are missing. The resolved headers are
synchronized into `src/Utils/3rd`, the include tree used by the library and
installed under `lib/include/Utils/3rd`. The licenses are collected in
`licenses3rd/`.

## Use it from your project

UtilsLite exports the CMake targets `utils::UtilsLite_Static` and, with
`UTILS_BUILD_SHARED=ON`, `utils::UtilsLite`.

```cmake
include( FetchContent )
FetchContent_Declare(
  UtilsLite
  GIT_REPOSITORY https://github.com/ebertolazzi/UtilsLite.git
  GIT_TAG        main
)
FetchContent_MakeAvailable( UtilsLite )

target_link_libraries( my_target PRIVATE utils::UtilsLite_Static )
```
