# Tensor KD-tree CUDA extension

This package implements an exact batched 3D KD-tree query whose persistent tree
state is represented by PyTorch tensors:

- `node_point[P]`: original point index stored at each node
- `left[P]`, `right[P]`: child node indices, `-1` for no child
- `axis[P]`: split axis (`0`, `1`, or `2`)
- `roots[B]`: root node for each batch

The builder runs once on CPU and copies the compact tree tensors back to the
point tensor's device. Queries run on the active PyTorch CUDA stream and return
`(index, squared_distance, valid)` with shape `[Q, k]`.

## Build and use

Put all files in one directory and run `example.py`. The Python wrapper uses
`torch.utils.cpp_extension.load` for JIT compilation.

Requirements:

- CUDA-enabled PyTorch
- a CUDA toolkit compatible with the installed PyTorch build
- a supported host C++ compiler

Limits:

- 3D float32 coordinates
- `1 <= k <= 16`
- exact search within a finite or infinite nonnegative radius
- tree must be rebuilt after changing point coordinates
- query outputs themselves are non-differentiable; use
  `differentiable_distances` to recompute selected distances with autograd
