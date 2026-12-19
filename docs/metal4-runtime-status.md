# Sunrise Metal 4 runtime status

This report distinguishes API availability from the command path used by the game. It is
checked against the checked-in `third_party/wgpu-hal` source and the pinned Metal-Rust
interop used by `sunrise-mod-render`.

## GPU culling validation update — 2026-12-19

The local development tree now includes a Metal-Rust / Metal 4 terrain-culling
and indexed-indirect drawing path. It shares resources with wgpu's existing
Metal backend. Ordinary wgpu work still uses its existing Metal command path;
this is not a complete Metal 4 backend migration.

On a Mac mini with Apple M6, the Video+ GPU Culling setting was enabled and
the game reported Metal 4 culling and terrain drawing on the current frame.
With the experimental ICB option enabled, it also reported GPU-generated ICB
drawing. Reusing one ICB for opaque and cutout pipelines caused missing opaque
terrain in this scene; allocating separate ICBs per pipeline restored it. The
ICB option remains experimental.

Hardware tests with Metal API and GPU shader validation enabled passed for the
scalar culling reference, visible and culled pixels, nonzero indirect offsets,
two terrain-style pipelines and multiple pages. A separate concurrent-submit
test checked 16 native compute outputs while another thread submitted 256 wgpu
command buffers. The native handoff waits on the specific wgpu submission fence;
native completion is still waited on by the CPU.

The same test world was inspected with ICB enabled and GPU Culling disabled:
four ground-level directions and one high forest/coast overlook showed no large
missing terrain. Pixel differences included changing clouds and water, so these
screenshots are not proof of exact parity. A five-second high-altitude camera
flight completed with ICB active; broader scenes and other hardware remain to
be tested. On one ground-level scene, a five-second ICB run without validation
averaged 44.6 FPS; the ordinary wgpu path previously showed about 97 FPS as an
instantaneous reading, so this is not a controlled performance comparison.

The sections below record the earlier bring-up state and have not been updated
to describe the later culling work.

## Earlier bring-up result

| Surface | Result | Evidence |
| --- | --- | --- |
| Launcher window rendering | Metal 4 not confirmed; launcher UI uses GPUI. | `sunrise-launcher` depends on GPUI; its explicit wgpu dependency is configured only with Vulkan/GLES for adapter limits. No Metal-Rust renderer is wired into the launcher window. |
| Game rendering backend | Native Metal backend, not Metal 4. | `sunrise-client-render` enables wgpu's `metal` backend. |
| Game command recording and submit | Traditional Metal command buffers. | `third_party/wgpu-hal/src/metal/command.rs` creates `MTLCommandBuffer` objects and render/compute/blit encoders; `third_party/wgpu-hal/src/metal/mod.rs` submits with `commit()` and presents with `presentDrawable`. |
| Metal 4 capability detection | Present, not a Metal 4 execution path. | `third_party/wgpu-hal/src/metal/adapter.rs` checks `MTLGPUFamily::Metal4` for capabilities. |
| Metal-Rust device bridge | HAL can wrap its exact native `MTLDevice` in the Metal-Rust safe facade. | `third_party/wgpu-hal/src/metal/device.rs` returns a facade device via the audited FFI owner. |
| Metal 4 command smoke test | Passed on the local M6. | `crates/sunrise-mod-render/src/render/metal.rs` obtains the wgpu HAL device, creates an MTL4 queue and allocator, records a buffer fill, submits, waits, and verifies all 16 readback bytes. |
| Texture import | Passed on the local M6. | The same real-device test imports a Metal-Rust texture into wgpu and checks its dimensions. This verifies import/identity, not external GPU synchronization. |
| Real Sunrise rendering | Passed on the local M6 using the built client and installed game resources. | The game loaded a world and presented frames through the existing Metal backend. |
| Real Sunrise frame interpolation fixture | Not verified. | The game process ran, but the fixture output directory stayed empty; no interpolated frame was captured. |

## Why Metal 4 is not a queue swap

The current HAL command encoder builds work through the legacy `MTLRenderCommandEncoder`,
`MTLComputeCommandEncoder`, and `MTLBlitCommandEncoder` interfaces. Metal 4 uses separate
`MTL4CommandBuffer` recording state, encoder APIs, allocator-backed command recording, and
queue submission of ended command-buffer batches. Presentation and resource hazard tracking
also have to remain correct. A new MTL4 queue alongside the current queue would not make the
existing game draws execute on it.

## Verified local API baseline

The pinned Metal-Rust checkout contains safe MTL4 queue/buffer typestates and render/compute
encoder facades. Sunrise pins the FFI and safe facade at the same revision. The installed macOS
SDK declares `newMTL4CommandQueue` as available starting macOS 26.0. The smoke test proves one
standalone Metal 4 submission on the HAL device's native device; Sunrise's regular wgpu queue is
still the legacy command path.

## Remaining work

| Item | State | Next evidence needed |
| --- | --- | --- |
| Fork branch and draft PR | Open: [sunrise PR #8361](https://github.com/sunrise-org/sunrise/pull/8361). | Maintainer review. |
| CI | Not run: the draft PR has no check jobs; contributor credentials cannot approve the upstream workflow. | Maintainer/admin enables the PR checks, then fix any failures. |
| Device bridge and isolated MTL4 submit | Implemented; M6 readback passed. | Continue using the bridge in the HAL execution path. |
| Resource creation and hazard tracking | Not migrated. | Map wgpu allocations, usage transitions, and cross-queue synchronization to Metal-Rust objects without breaking wgpu lifetime and validation rules. |
| Render/compute/blit command recording | Not migrated. | Add MTL4 encoders behind the HAL interfaces and verify parity for each operation family. |
| Queue submit and presentation | Not migrated. | Submit regular wgpu work through MTL4 and present real `CAMetalDrawable` frames with correct frame lifetime. |
| Frame interpolation fixture | Implemented, but did not capture output in the live run. | Trigger the configured frame-generation path and verify that the captured output is a generated intermediate frame. |

The isolated MTL4 smoke test is a device/queue/submit/synchronization proof only. It does not claim
that game rendering uses Metal 4; that requires the remaining HAL migration and real drawable
presentation tests above.

## Latest local validation

On 2026-12-19, the ignored real-device test was rerun on a Mac mini with Apple M6 and macOS
27.2.1. Command:

```sh
cargo test -p sunrise-mod-render --lib imports_a_metal_texture_into_the_matching_wgpu_device -- --ignored --nocapture
```

Result: passed (1 test, 0 failures). The test created the MTL4 queue from wgpu-hal's retained
device, submitted a Metal 4 buffer fill, read back all 16 expected bytes, and imported a
Metal-Rust texture into the same wgpu device. The import routine checks native `MTLDevice`
pointer identity before creating the HAL texture. This closes the audited device-import and
standalone MTL4-submit proof on the local machine. It does not yet connect a wgpu render
submission or game drawable to that MTL4 queue.
