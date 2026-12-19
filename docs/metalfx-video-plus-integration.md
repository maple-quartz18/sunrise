# MetalFX in Video+

Video+ offers MetalFX spatial scaling and frame interpolation on a supported active
Metal device. The spatial option renders the world at half the output width and height
and composites the scaled result before the hand, world views and HUD. The frame
interpolation option uses Sunrise's existing frame-generation targets and presenter.
These are independent choices and can run together.

The player-facing choices are gated by the active device's Metal 4 MetalFX capability;
spatial scaling also checks the frame format and creates a scaler for the actual
textures. Descriptor and allocation failures are logged; a saved selection represents
a request and by itself does not prove the effect is running. MetalFX spatial scaling does
not use temporal history; the separate TAA path remains available. Shader packs that
own final world composition do not use the standard spatial post path.

## Frame and command-queue flow

```text
wgpu world rendering + output ordering pass
    ↓ wgpu submission-fence event
MTL4FXSpatialScaler on a Metal 4 queue, when selected
    ↓ Metal shared event
wgpu spatial composite and frame-generation input preparation
    ↓ wgpu submission-fence event
MTL4FXFrameInterpolator on a Metal 4 queue, when selected
    ↓ Metal shared event
wgpu generated-frame composite, overlay and HDR output
    ↓
existing presenter: generated frame, then real frame
```

The Metal 4 effects use the same native Metal device and retained textures as the
wgpu renderer. They have their own Metal 4 command queues: this is an explicit
cross-queue integration, not a claim that all wgpu rendering commands use Metal 4.
The wgpu submission fence gates each effect's producer inputs. Its completion event
is registered under the wgpu submission lock and gates the corresponding consumer
command buffers. Texture initialization and per-frame ordering passes keep wgpu's
resource tracker aware of reuse; Metal-Rust retains native resources through the GPU
work. Allocator slots are reused only after completion; if all slots are busy, a
new slot keeps the render thread from waiting for GPU completion. Completed
surplus slots are released after 120 submissions without reuse, avoiding churn
when multiple submissions routinely overlap. The pool can grow with
the number of in-flight submissions, so sustained producer overload
still needs upstream frame pacing. Asynchronous interpolation requires a shared
producer event and returns an error if one is unavailable.

On macOS the frame-generation consumer can be finished and submitted on Sunrise's
submit thread. The Metal HAL retains the shared event independently; registration
and the queue submission run together under wgpu's submission lock. Only after
that submission does the worker hand the frame pair to the presentation thread.
`SUNRISE_SUBMIT_THREAD=0` disables this path. Frames requiring synchronous
readback, error scopes, first-frame handling, or reconfiguration still submit on
the render thread. Subsequent queue access can wait for an outstanding CPU-side
submission; this is not a claim that the renderer never blocks.
At runtime, the one-time `consumer handed to submit thread` and `camera matrices
active` log messages identify those paths when they actually run. A matrix log
does not by itself establish correct image quality or presentation timing.

Before assigning textures, both effects check the actual native usage flags
against the requirements reported by that effect. Output textures must also use
private Metal storage. The bridge validates 2D, single-sample, single-layer and
single-mip layouts before passing wgpu textures to MetalFX.

The interpolator receives full-size scene colors, render-size reversed-Z depth, and
render-size motion vectors converted from Sunrise's previous-minus-current UV
vectors to pixels. The vectors include tracked entity motion where available and
camera reprojection elsewhere. The input color is the non-jittered post-processed
world; the interpolator's jitter offsets are zero. `deltaTime` is the elapsed time
between render starts, independently of the presenter's smoothed pacing interval.
A gap over 250 ms resets interpolation history. Other history resets include mode
changes, resize, scene reset and large camera teleports. These inputs do not yet
constitute a claim of complete motion coverage for every particle, shader-pack effect
or animated surface.

On macOS 27 and newer, MetalFX also receives the unjittered projection and
world-to-view transform used by Sunrise. The view matrix uses a stable nearby
world origin to preserve precision at large coordinates; rebasing that origin
resets interpolation history. On older systems without the matrix selectors,
the existing camera and object motion vectors remain in use.

The presenter has its own thread and reuses frame textures. For a ready generated
frame it submits and presents the generated image followed by the real image. Hand
and HUD overlays are handled by Sunrise's existing paths. With
`SUNRISE_FRAMEGEN_DEBUG=generated`, the HDR debug view binds the actual MetalFX
output rather than the FSR output.

## Validation and limits

- On Apple M6, Metal API Validation runs have exercised spatial scaling and
  interpolation together, including HDR and SDR. A 120-presentation trace recorded
  60 generated and 60 real frames alternating. Presentation counts alone do not
  establish visual correctness or performance.
- A controlled moving-pattern test compares the combined spatial/interpolation
  output with a separately rendered midpoint. A replay of an existing Sunrise scene's
  color, depth and motion inputs also checks that output differs from both endpoints
  in moving regions. The recorded scene has no independently rendered midpoint, so
  that replay alone is not proof of the motion's exact intermediate position.
- Event-gated scaling was submitted from a worker while its Metal 4 producer was
  held behind a shared event and another thread submitted unrelated wgpu work;
  the consumer did not finish early and its pixels were correct after release.
  Another test verifies the submit worker hands the expected frame pair to a test
  presentation channel after submission. Neither test establishes actual window
  presentation timing for the new threaded path.
- Half-resolution motion tests cover horizontal and vertical movement. In the tested
  pattern, the current input-pixel scale matched the midpoint scanline; an additional
  factor of two displaced it. On macOS 27, matching camera matrices and full motion
  vectors also produced the expected midpoint in both directions, for both pure
  camera movement and combined camera/object movement. These results do not cover
  every scene or device.
- In the combined spatial/interpolation synthetic pattern, a moving image with
  zero motion vectors produced midpoint RGB error about 170 without camera matrices
  and 710 with them. Supplying a matching camera transform and motion vectors reduced
  that error to 0 in the same test; endpoint errors were about 75,600. This isolates
  the effect of missing motion in this pattern, not the quality of every scene.
  In-game comparison remains necessary.
- Translucent item motion now recognizes HDR and render flags in the upper layer
  bits. A GPU test verifies a visible item that does not write depth retains its
  own motion vector rather than being treated as background.
- Apple's Metal 4 guidance places frame interpolation after tone mapping. Sunrise's
  layered HDR path currently interpolates the world before `draw_overlay` runs the
  HDR tone curve; the generated and real frames are tone-mapped afterward. The
  constant-brightness spatial test preserves values above 1, but neither that test
  nor the current HDR interpolation tests establish equivalence to Apple's ordering.
  The HDR pipeline needs a separate tone-mapped world input and matching output
  composition before this discrepancy can be considered resolved. See
  <https://developer.apple.com/videos/play/wwdc2025/211/>.
- The interpolator can now accept a separately prepared world texture and resets
  history when switching to or from it. A Metal GPU test checks the tone-mapped
  input and its output; the production renderer does not yet select this input,
  because generated-frame overlays still need matching post-tone-map composition.
- No comparative frame-time, GPU-time or energy benchmark is claimed. Dynamic
  objects, particles, transparency, shader packs, resize and HDR transitions need
  broader in-game visual coverage.

The manual hardware tests require an Apple Metal 4/MetalFX device. For example:

```sh
MTL_DEBUG_LAYER=1 cargo test -p sunrise-client-render --lib \
  metalfx_spatial_and_interpolation_share_the_render_pipeline --locked -- --ignored --nocapture
MTL_DEBUG_LAYER=1 cargo test -p sunrise-metalfx --lib \
  interpolates_with_half_resolution_depth_and_motion --locked -- --ignored --nocapture
```

To replay an already recorded live fixture without writing a new capture, set
`SUNRISE_METALFX_REPLAY_DIR` to its directory and run the ignored test
`gfx::frame_gen::live_fixture_tests::metalfx_replays_live_scene_inputs`.
The complete manual test inventory is in `tools/ci/ignored-tests/`.

## Implementation locations

- `crates/sunrise-metalfx`: Metal-Rust effect setup, native texture ownership,
  Metal 4 submissions, motion conversion and completion events.
- `third_party/wgpu-{hal,core}` and `third_party/wgpu`: Metal event gates and
  submission-scoped preparation at the audited HAL boundary.
- `crates/sunrise-client-render/src/gfx/world_post.rs` and `gfx/frame/`: world
  scaling, composition and renderer submissions.
- `crates/sunrise-client-render/src/gfx/frame_gen/`: input preparation, history,
  interpolation and presentation.
- `extras/mods/video-plus/src/screen.rs`: player-facing capability-gated choices.
