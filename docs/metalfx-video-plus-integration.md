# MetalFX Spatial in Video+

Video+'s upscaling selector now has a `MetalFX Spatial (2x)` choice. It renders the
world at half the output width and height, runs Apple's `MTLFXSpatialScaler`, and
composites the result before Sunrise draws the hand, world views, and HUD. Selecting
the mode disables TAA for that frame; the existing antialiasing option still controls
the final FXAA pass.

## Frame and command-buffer flow

```text
Sunrise world passes (wgpu)
    ↓
low-resolution world color target
    ↓
MTLFXSpatialScaler (a fresh native encoder from wgpu's Metal HAL)
    ↓
full-resolution composite (wgpu, next command buffer on the same queue)
    ↓
hand / overlays / HUD → present
```

wgpu forbids mixing its safe command-recording API with `CommandEncoder::as_hal_mut`
on one encoder, and the raw encoder must not contain queued safe commands. Sunrise
therefore records the world and a one-time output clear, closes that wgpu encoder,
encodes MetalFX into a fresh raw-HAL encoder, then records the composite in another
fresh wgpu encoder. The command buffers are submitted together, in order, to the
renderer’s existing wgpu queue. This keeps MetalFX between the low-resolution world
draw and the full-resolution composite without CPU waits or a second Metal queue.

The output texture is cleared once when its allocation is first used. That tells wgpu's
initialization tracker the texture is initialized; MetalFX overwrites it in the next
command buffer before the composite reads it. Recreated targets get a new output and
are initialized on their first frame. The bridge retains the wgpu input and output
allocations for the scaler's lifetime.

## Support and fallback

The mode runs only when the active wgpu device is the Metal backend, the frame format
is supported, and MetalFX's spatial descriptor reports support. Unsupported formats, descriptor
configuration failures, allocation validation errors, or scaler creation failures
fall back to the existing native-resolution/TAA path and are logged. If encoding fails
for an individual frame, Sunrise composites the low-resolution world for that frame.

Spatial scaling does not use motion vectors or temporal history. The existing TAA
path remains available separately. Metal 4FX is not used here: the scaler is
`MTLFXSpatialScaler`, encoded into the `MTLCommandBuffer` owned by wgpu.
The initial integration covers Sunrise's standard world post path. Shader packs that
own final world composition and the existing frame-interpolation route retain their
own post chains.

## Implementation locations

- `crates/sunrise-metalfx`: safe Sunrise bridge; unsafe wgpu HAL access is isolated here.
- `third_party/wgpu-hal/src/metal/command.rs`: audited MetalFX encode into the active
  wgpu-owned Metal command buffer.
- `crates/sunrise-client-render/src/gfx/world_post.rs`: scaled target creation, scaler
  lifetime, and final composite selection.
- `crates/sunrise-client-render/src/gfx/frame/post.rs` and `gfx/frame/submit.rs`:
  ordered command-buffer split and submission.
- `extras/mods/video-plus/src/screen.rs`: player-facing setting.

The code compiles through `sunrise-client-render`. Real-game pixels, Metal validation
diagnostics, frame timing, and the selected setting's save/reload behavior still require
the runtime GPU pass before marking this feature fully verified.
