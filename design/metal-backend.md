<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->

# Metal backend for Warp on Apple Silicon

**Status**: Stage 1 placeholder implemented; Stage 1 inventory and merge gates pending.

This plan was developed across four draft planning PRs. Merging a plan does not
establish backend support. Implementation requires incremental changes and
the gates below; each stage can need multiple PRs rather than one oversized change.

## Motivation

The macOS arm64 wheel runs Warp on the CPU only. The goal is to accelerate existing
Warp programs on Apple GPUs while preserving the CPU path, the macOS 11 wheel
baseline, and NVIDIA CUDA behavior on Linux and Windows.

## Requirements

| Stage | Deliverable | Release boundary |
| --- | --- | --- |
| 1 | Unavailable Metal placeholder at the Warp GPU backend boundary | No new device, dependency, or behavior by default |
| 2 | Opt-in GPU execution for high-value portable workloads | Demonstrable end-to-end speedup; unsupported features fail explicitly |
| 3 | Coverage of every CUDA dependency in Warp | Portable Warp API parity with documented, tested treatments for platform-specific contracts |
| 4 | General CUDA compatibility | Separate, blocked until full scope and feasibility can be demonstrated |

The planning branches are `whyj/metal-01-placeholder`,
`whyj/metal-02-critical`, `whyj/metal-03-warp-parity`, and
`whyj/metal-04-cuda-compatibility`, in that order. Each planning PR targets the
preceding branch, with the first targeting `main`. Once the plan is approved,
implementation PRs must be based on the then-current `main` and merged in
dependency order; the planning stack is not an implementation schedule.

“Drop-in” initially means existing **portable Warp source** can select a different
device. It does not mean `cuda:0` maps to Metal, CUDA pointers or stream handles
work on Metal, or NVIDIA binaries and libraries can be loaded by Metal. No Intel
Mac revival is planned.

## Design and code review

| Boundary | Current code and implications |
| --- | --- |
| Build and wheels | [`build_lib.py`](../build_lib.py) excludes Darwin from CUDA/MathDx; [`CMakeLists.txt`](../CMakeLists.txt) rejects CUDA on Apple; [`build_dll.py`](../warp/_src/build_dll.py) and [`setup.py`](../setup.py) build and package the native libraries. Wire Metal into both build front ends and include new sources and headers in wheel/sdist manifests and CI cache keys as needed. |
| Host runtime | [`context.py`](../warp/_src/context.py) owns device enumeration, ctypes bindings, allocation, streams, graphs, launch and copy. [`warp.cpp`](../warp/native/warp.cpp) exports CUDA-disabled stubs; [`warp.cu`](../warp/native/warp.cu) and [`cuda_util.cpp`](../warp/native/cuda_util.cpp) call Runtime/Driver APIs. A library exporting CUDA symbols alone would not satisfy these device and launch contracts. |
| Compiler | [`codegen.py`](../warp/_src/codegen.py), `ModuleBuilder` in `context.py`, and [`build.py`](../warp/_src/build.py) emit and build CPU C++ or CUDA source, PTX and cubins. NVRTC, LLVM CUDA, nvJitLink, CUDA headers/intrinsics and MathDx LTO are distinct dependencies; Metal also needs a kernel language target, launch ABI and artifact format. |
| Native services | CUDA translation units in [`warp/native`](../warp/native) implement array operations, deterministic reductions, scan/sort/run-length encoding, sparse operations, geometry and volumes, and APIC support. Several use CUB; [`tile.h`](../warp/native/tile.h) and [`mathdx.cpp`](../warp/native/mathdx.cpp) have separate tile and library dependencies. Porting the host shim leaves these untouched. |
| Interop and tooling | [`types.py`](../warp/_src/types.py), [`dlpack.py`](../warp/_src/dlpack.py), [`torch.py`](../warp/_src/torch.py), [`cutile.py`](../warp/_src/cutile.py), and the [C++ examples](../warp/examples/cpp/) carry device identity, raw pointer and artifact assumptions. A CUDA array interface or CUDA DLPack tag on a Metal allocation would be incorrect. |
| Test discovery | [`unittest_utils.py`](../warp/tests/unittest_utils.py) registers CPU and CUDA variants; [`test_examples.py`](../warp/tests/test_examples.py) and the FEM example harness run selected subprocesses, not every shipped example. A green current macOS job can mean no GPU code ran. |

The current review identifies the major integration boundaries, not a complete
symbol-by-symbol compatibility inventory. Producing that inventory, with an owner
and executable conformance case for each entry, is a Stage 1 deliverable. Key
risks include CUDA-specific device identity and pointer ownership, dynamically
generated backward code, GPU memory ordering and lifetime, fixed-width CUDA
warp operations, numerical types and atomics absent on some Apple GPUs, and
platform-specific external dependencies. Never silently narrow precision or
return a success-shaped placeholder for an unsupported operation.

Existing examples have different prerequisites. For example, the
[NCCL Jacobi example](../warp/examples/distributed/example_jacobi_nccl.py)
requires NVIDIA CUDA devices and NCCL, and the
[CUBIN example](../warp/examples/cpp/00_cubin_launch/compile_kernel.py)
requires an NVIDIA CUDA artifact. These remain required on their existing
supported platforms; the Stage 1 placeholder cannot make them run on macOS.

### Stage 1: Wire an unavailable Metal placeholder

1. Define the minimal private backend operations at the Warp boundary: probe,
   allocate/release, copy, load/unload, launch, wait and query capabilities.
   Record which `wp_cuda_*` operations this boundary covers. Keep the existing
   CUDA ABI and dispatch intact; route only the new backend through this seam.
2. Provide an Apple arm64-only build option and an unavailable backend that
   reports a diagnostic reason and rejects explicit execution. No GPU is
   enumerated, `cuda:*` remains NVIDIA-only, and CPU remains the macOS default.
   Keep both build paths usable without Metal enabled. Weak-link or load Metal
   at runtime if required to preserve the existing deployment target; verify on
   the minimum OS rather than assuming a current SDK guarantees compatibility.
3. Inventory supported-platform tests and shipped Python/C++ examples before
   changing device selection. Record prerequisites, invocation, device,
   expected numerical/artifact result and baseline status for each example.
   Include distributed, interop, graphical, tile and C++ examples, not just
   the examples registered by the unit suite.
4. Build a traceable feature matrix for every `wp_cuda_*` call, CUDA Runtime
   and Driver call, compiler toolchain input and output, native CUDA
   translation unit, and CUDA-only public API. Record source, behavior,
   tests, required hardware, proposed stage, and whether an equivalent,
   explicit rejection, or genuine CUDA compatibility is required. Include
   downstream pointers, streams, device libraries, and optional dependencies.
   The matrix must identify unresolved entries rather than assuming that a
   private shim can implement them.
5. Add negative tests for unavailable selection, disabled builds and missing
   system support; check import, device enumeration, allocation, CPU launch,
   cleanup and diagnostic propagation. Preserve behavior and CUDA test results
   on existing platforms. Provision the GPU runner and establish the example
   and test baselines before advertising Metal in Stage 2.

Prefer a Warp-internal compatibility boundary and an MSL target over exporting
`libcuda` shims or beginning with a PTX translator. This keeps NVIDIA-specific
ABI promises out of the first three stages and lets Warp use its own kernel IR.

#### Placeholder implementation

The opt-in build flags are `--metal-placeholder` for `build_lib.py` and
`-DWARP_ENABLE_METAL_PLACEHOLDER=ON` for CMake. Both default to off and target
macOS arm64 only. No Metal device is registered, no Metal framework is
linked, and initialization and device enumeration do not probe Metal. On
explicit selection of `metal` or `metal:N`, the private native probe reports
an unsupported target, disabled build, missing framework or entry point, or
an enabled placeholder without execution support. The probe checks only the
system API, not the presence of a usable GPU.

The private boundary resolves backend availability before creating a `Device`.
The contracts below describe the subsequent operations on an available device;
the placeholder cannot reach them and does not create fake handles, call CUDA,
or fall back to the CPU.

| Private operation | Contract | Existing CUDA counterparts (unchanged) |
| --- | --- | --- |
| Probe | Report available devices or the reason the backend is unavailable. | `wp_cuda_driver_is_initialized`, `wp_cuda_device_get_count`, `wp_cuda_device_get_primary_context` |
| Allocate / release | Own and release backend memory on its device, respecting outstanding work. | `wp_alloc_device_default`, `wp_alloc_device_async`, `wp_alloc_device_managed`, `wp_free_device_default`, `wp_free_device_async` |
| Copy | Transfer bytes between host and device memory or between backend allocations, with explicit ordering. | `wp_memcpy_h2d`, `wp_memcpy_d2h`, `wp_memcpy_d2d`, `wp_memcpy_p2p`, `wp_memcpy_batch`, `wp_array_copy_device` |
| Load / unload | Own a backend module and resolve its kernel entry points. | `wp_cuda_load_module`, `wp_cuda_get_kernel`, `wp_cuda_unload_module` |
| Launch | Submit a kernel and its arguments to the backend for execution. | `wp_cuda_launch_kernel` |
| Wait | Wait for work to finish and report execution errors. | `wp_cuda_context_synchronize`, `wp_cuda_stream_synchronize`, `wp_cuda_event_synchronize`, `wp_cuda_context_check` |
| Query capabilities | Report device and kernel limits, memory capabilities and supported execution features. | `wp_cuda_device_get_*`, `wp_cuda_device_is_*`, `wp_cuda_get_kernel_properties`, `wp_cuda_get_kernel_static_shared_memory` |

This mapping covers the minimal dispatch boundary, not the full CUDA
dependency inventory. Features such as CUDA context management, IPC, graphs,
profiling, and CUDA interop are unresolved for Metal.

**Exit:** Disabled and placeholder-enabled builds import and run on Apple Silicon,
device probing and a real CPU launch show the same default behavior, and explicit
Metal selection is rejected clearly. Both build front ends and the installed
wheel work; existing CPU and NVIDIA lanes and supported examples pass. The
inventory is complete and reviewed, and the Metal runner is demonstrated.
No new skips or default-device changes.

### Stage 2: Accelerate critical portable workloads

Implement a real, explicitly selected `metal:0` device without changing the
default device or claiming CUDA identity. First prove that the selected macOS
deployment target can compile and execute a minimal generated Metal kernel
using an available, distributable toolchain. Resolve any runtime compiler or
Xcode dependency before promising wheel support; do not assume macOS 11
supports every required feature.

1. Extend device discovery and capability queries independently of CUDA
   ordinals. Implement Metal buffers, bounds-checked array views, uploads,
   downloads, copies, destruction and ownership. Specify queue ordering,
   synchronization, host visibility, error propagation, concurrent use,
   resource retention through command completion and process shutdown.
2. Lower a defined Warp kernel subset to Metal Shading Language from Warp's
   existing code generator, with a documented buffer/argument/launch ABI.
   Support thread IDs, control flow, scalar and vector arithmetic, array
   access, and required FP32 and integer operations. Implement reverse-mode
   derivatives for the advertised subset. Key cached artifacts by backend,
   compiler options, toolchain, device features and relevant OS version;
   reject invalid or unsupported source before dispatch.
3. Implement the primitive operations actually required by the chosen
   workloads, including appropriate atomics and reductions. Validate
   synchronizing and asynchronous copies, zero-length arrays, strided views,
   data races and command failures. Reject unsupported dtypes, operations,
   interop and CUDA-only options explicitly; never reinterpret an Apple buffer
   as a CUDA pointer or silently move work to the CPU.
4. Define the first capability matrix from a reproducible workload set:
   elementwise/SAXPY, a particle-style update with atomics, and one portable
   forward-and-backward example. List required builtins and dtypes and record
   each unavailable feature and affected example. Extend device test
   registration and the example harness so portable tests genuinely execute on
   Metal; CUDA-specific tests must remain CUDA-specific.

**Performance gate:** On a named Apple Silicon model, macOS and Xcode version,
compare Metal with the same machine's current multithreaded CPU backend at
three fixed problem sizes per workload. Publish inputs, thread settings, warmup,
sample counts, medians and dispersion, device synchronization, and both
steady-state and end-to-end times including transfers. Report cold compile and
cache-hit latency separately. The proposed acceptance target is at least 2x
end-to-end median speedup on two of the three representative workloads at a
declared nontrivial size, with numerically verified outputs and no unreported
regressions. If measurements cannot meet it, revise scope or obtain agreement
before declaring the stage complete; do not weaken correctness gates.

**Exit:** A required physical Apple GPU lane verifies enumeration, a real
compiled kernel, memory ownership, forward/backward results against CPU and
advertised example outputs. Report exact test and example counts and all
unsupported capabilities; execute all previously supported tests and examples
on their existing platforms. Wheel installation and fallback-free diagnostics
work on the supported OS matrix. Publish the performance evidence above.

### Stage 3: Cover Warp's CUDA-dependent capabilities

Use the Stage 1 inventory as the checklist. For each entry, implement a
semantically equivalent Metal implementation, an explicitly specified and
tested portable alternative, or an explicit unsupported result for a
CUDA-specific contract. An unsupported result is honest capability coverage,
not CUDA feature parity; no such entry may be counted as fully implemented.
Full parity is blocked until every entry has an equivalent implementation.

Work in dependency order, splitting implementation into reviewable PRs:

1. Complete language and generated forward, reverse and forward-mode
   differentiation coverage, including types, precision, indexing, user
   functions, control flow, vector/matrix operations, deterministic behavior,
   atomics and synchronization. Validate barrier convergence, subgroup width
   assumptions and numerical edge cases. Investigate FP64 and 64-bit atomic
   support on each target GPU/OS; if unavailable, evaluate correct emulation
   against CPU and CUDA or document an explicit limitation, never FP32
   substitution.
2. Port runtime services: multidimensional/strided arrays and views, fill,
   copy, scan, reductions, sorting, run-length encoding, sparse operations,
   memory allocators, queues, events, capture/replay and error propagation.
   Define semantic differences for ordering, capture, graph allocations and
   multi-device behavior rather than mapping CUDA handles directly.
3. Port native geometry and simulation services: BVH construction/refit and
   traversal, mesh and intersection queries, hash grids, sparse volumes,
   textures and sampling, deterministic reductions, APIC and their
   derivatives. Replace CUDA/CUB/cuBQL dependencies with equivalent
   implementations where necessary. Validate construction, updates, boundary
   conditions and query results against CPU and existing CUDA references.
4. Port tiles and relevant linear algebra, FFT, sparse and FEM paths, including
   shared memory, reductions, block synchronization, solver accuracy and
   gradients. Assess cuBLASDx/cuFFTDx/cuSolverDx and CUDA LTO dependencies
   separately: source-compatible Metal algorithms are not binary-compatible
   replacements. Cover core, geometry, FEM, optimization and tile examples.
5. Specify interop and AOT separately. Only expose DLPack Metal or framework
   interop after validating device tags, allocation representation, ownership,
   lifetime and synchronization with actual consumers. CUDA array interface,
   CUDA stream/pointer APIs, CUBIN/PTX, CUDA graphics and third-party CUDA
   extensions remain CUDA-specific unless real compatible behavior is
   demonstrated. Test every claimed import/export round trip and negative case.

**Exit:** The reviewed inventory has no unclassified Warp dependency; every
claimed portable capability has passing CPU/Metal differential tests and
corresponding examples, including backward and error-path cases. All existing
CPU and NVIDIA lanes and supported-platform examples pass. Publish the complete
matrix of equivalents, explicit alternatives, unsupported CUDA contracts and
tests; do not describe the stage as full Warp/CUDA parity while any required
entry is missing or semantically different. Obtaining strict parity may require
separate decisions on hardware-incompatible features.

### Stage 4: General CUDA compatibility feasibility

This is a research and product decision gate, not a commitment that Metal can
implement all CUDA features. CUDA is a versioned, expanding ecosystem, not a
finite Warp API. Before any implementation is approved, freeze a specific CUDA
Toolkit/Driver version, platform and architecture, API and ABI, compiler
inputs, libraries and conformance suite. List versioned symbol inventories and
document excluded or unimplementable contracts; obtain a separate decision on
whether the resulting scope is worth building and legally distributable.

Evaluate, with representative runnable prototypes:

1. CUDA Runtime and Driver ABI, context/stream/event/error behavior, pointer
   and address-space semantics, unified and pinned memory, allocation
   lifetimes, graph capture, IPC, peer access and multi-process behavior.
2. CUDA C++ compilation, NVRTC, PTX and CUBIN inputs, linking, device
   libraries, dynamic parallelism, inline PTX, subgroup and memory-model
   semantics, precision, supported architectures and debugging/profiling.
   A Warp-to-MSL generator is not a general CUDA compiler or NVIDIA binary
   translator.
3. NVIDIA SDK and ecosystem libraries, CUDA graphics and third-party framework
   interop. Identify licensing and redistribution limits and hardware or
   operating-system dependencies, including NCCL/NVSHMEM and NVIDIA-specific
   facilities. Never promise that unmodified proprietary NVIDIA libraries or
   GPU binaries work without a demonstrated compatible execution path.
4. A versioned conformance program, independent of Warp, that tests positive,
   negative, concurrency, error and numerical behavior against the specified
   NVIDIA reference implementation. Include real applications, performance,
   security, maintenance, toolchain updates and compatibility reporting.

**Exit:** A separately approved specification and feasibility report define
the exact claimed compatibility level and all exceptions; any implementation
must pass its conformance suite as well as all previous gates. A claim of
*all CUDA features* is blocked unless every feature of the frozen scope,
including binaries, SDKs and hardware-specific contracts, is demonstrated.
Future or unspecified CUDA releases cannot be claimed in advance.

## Testing strategy and merge gates

- Every implementation PR must pass `uv run --extra dev -m warp.tests -s autodetect`
  on macOS CPU and the existing Linux/Windows CPU and NVIDIA CUDA lanes. Preserve
  their existing feature, debug and interoperability jobs. Build and install
  the arm64 wheel in a clean environment and exercise the minimum supported CPU
  deployment target; confirm the selected Xcode/OS/GPU matrix for Metal separately.
- Introduce a required real Apple Silicon GPU lane when Stage 2 advertises a
  device. Assert Metal enumeration, execution of a known kernel, and expected
  test and example counts. Compare JUnit case results and skip reasons against
  the baseline; test selection must never silently omit an advertised capability.
  Keep the macOS CPU lane with Metal disabled. Cover both GitHub and GitLab
  where applicable; provision hardware runners if hosted runners cannot expose
  a usable GPU.
- Run the complete example inventory on each example's supported device, not
  just the subprocess subset in the unit suite. Use short deterministic inputs,
  numeric checks and artifact checks; use a graphical runner for examples that
  cannot run headless and the requisite multi-process/GPU runners for distributed
  examples. Keep NVIDIA-only originals passing on NVIDIA and portable examples
  passing on macOS CPU at every stage. Run portable examples on Metal as their
  dependencies land. Track all not-yet-portable examples explicitly; add no
  blanket skips. A requirement that every unmodified NVIDIA-only example run
  on macOS from Stage 1 is incompatible with a no-op placeholder.
- Publish wheel/build logs, test and example reports, and any capability matrix
  changes on each implementation PR before requesting merge. Draft planning
  diffs are not evidence that these gates have passed.
