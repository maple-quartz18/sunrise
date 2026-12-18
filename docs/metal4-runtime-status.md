# Sunrise Metal 4 runtime status

This report distinguishes API availability from the command path used by the game. It is
checked against the checked-in `third_party/wgpu-hal` source and the pinned Metal-Rust
interop used by `sunrise-mod-render`.

## Current result

| Surface | Result | Evidence |
| --- | --- | --- |
| Launcher window rendering | Metal 4 not confirmed; launcher UI uses GPUI. | `sunrise-launcher` depends on GPUI; its explicit wgpu dependency is configured only with Vulkan/GLES for adapter limits. No Metal-Rust renderer is wired into the launcher window. |
| Game rendering backend | Native Metal backend, not Metal 4. | `sunrise-client-render` enables wgpu's `metal` backend. |
| Game command recording and submit | Traditional Metal command buffers. | `third_party/wgpu-hal/src/metal/command.rs` creates `MTLCommandBuffer` objects and render/compute/blit encoders; `third_party/wgpu-hal/src/metal/mod.rs` submits with `commit()` and presents with `presentDrawable`. |
| Metal 4 capability detection | Present, not a Metal 4 execution path. | `third_party/wgpu-hal/src/metal/adapter.rs` checks `MTLGPUFamily::Metal4` for capabilities. |
| Metal-Rust | Texture interop only. | `crates/sunrise-mod-render/src/render/metal.rs` imports Metal-Rust textures into the existing wgpu Metal device. It does not own wgpu's queue, encoders, submission, or presentation. |
| Real Sunrise frame fixture | Implemented in the working tree; requires game assets/runtime to execute. | `crates/sunrise-client-render/src/gfx/frame_gen/fixture.rs` captures a real renderer fixture for frame generation and Metal texture interop. |

## Why Metal 4 is not a queue swap

The current HAL command encoder builds work through the legacy `MTLRenderCommandEncoder`,
`MTLComputeCommandEncoder`, and `MTLBlitCommandEncoder` interfaces. Metal 4 uses separate
`MTL4CommandBuffer` recording state, encoder APIs, allocator-backed command recording, and
queue submission of ended command-buffer batches. Presentation and resource hazard tracking
also have to remain correct. A new MTL4 queue alongside the current queue would not make the
existing game draws execute on it.

## Verified local API baseline

The pinned Metal-Rust checkout (`../metal-rust`, local branch `codex/metal4-metal-rust-renderer`)
contains safe MTL4 queue/buffer typestates and render/compute encoder facades. The installed
macOS SDK declares `newMTL4CommandQueue` as available starting macOS 26.0. The repository's
current wgpu HAL does not depend on Metal-Rust and has no MTL4 command path.

## Next implementation boundary

The next implementation belongs in the wgpu fork (`third_party/wgpu-hal`): add a separately
selectable MTL4 execution backend behind the existing wgpu Metal API, then prove one minimal
render submission and drawable presentation before migrating the full encoder. The runtime
fixture and texture import are prerequisites for testing the shared-device handoff, not proof
that this migration is complete.
