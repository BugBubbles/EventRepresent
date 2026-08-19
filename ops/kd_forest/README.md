# Tensor KD-tree CUDA extension

This package implements an exact batched 3D KD-tree whose persistent tree state
is represented by PyTorch tensors:

- `node_point[P]`: original point index stored at each node
- `left[P]`, `right[P]`: child node indices, `-1` for no child
- `axis[P]`: split axis (`0`, `1`, or `2`)
- `roots[B]`: root node for each packed batch item

## Device behavior

`build(points, point_ptr)` preserves the input device.

- CPU points use the compact CPU reference builder.
- CUDA points dispatch directly to `kd_build_cuda` in
  `kd_forest_cuda.cu`. The input coordinates and packed pointers remain on the
  active CUDA device, and `node_point/left/right/axis/roots` are allocated and
  populated there. There is no CUDA -> CPU -> CUDA staging in the build path.
- CUDA KD-tree queries run on the current PyTorch CUDA stream and return
  `(index, squared_distance, valid)` with shape `[Q, neighbor_count]`.

The CUDA builder follows the same KD split rule as the CPU reference path: each
subtree chooses the coordinate axis with the largest span and places the
axis-wise median at the node, using original point index as the tie breaker.
The resulting tree is therefore compatible with the existing exact
radius-bounded KD-tree query and its split-plane pruning logic.

## Build and use

The Python wrapper uses `torch.utils.cpp_extension.load` for lazy JIT
compilation.

Requirements:

- CUDA-enabled PyTorch
- a CUDA toolkit compatible with the installed PyTorch build
- a supported host C++ compiler

Limits:

- 3D float32 coordinates
- `1 <= neighbor count <= 16`
- exact KD-tree traversal within a finite or infinite nonnegative radius
- tree must be rebuilt after changing point coordinates
- query outputs themselves are non-differentiable; selected neighbors are used
  by the differentiable DGA feature path
