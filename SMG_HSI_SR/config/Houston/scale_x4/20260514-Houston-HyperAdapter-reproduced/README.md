# HyperAdapter (Reproduced)

This folder is isolated from the main experiment tree.

- Goal: reproduce the public paper idea of `HyperAdapter` on top of the current `HyperSIGMA` SR pipeline.
- Scope: paper-inspired reproduction, not the unavailable official implementation.
- Core switches:
  - `use_sspm: true`
  - `after_adapter: true`
  - `enable_um: false`
  - `use_um_guide: false`

Runs from this folder will write to a separate checkpoint subtree with the same folder name.
