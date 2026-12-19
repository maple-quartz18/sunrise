#!/usr/bin/env python3
"""Keep the documented Sunrise Metal/Metal 4 runtime distinction tied to source."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
checks = {
    "third_party/wgpu-hal/src/metal/command.rs": [
        "queue.commandBuffer()",
        "queue.commandBufferWithUnretainedReferences()",
        "MTLRenderCommandEncoder",
        "MTLComputeCommandEncoder",
    ],
    "third_party/wgpu-hal/src/metal/mod.rs": [
        "cmd_buffer.raw.commit()",
        # Keep both paths visible: Metal-Rust's Metal 4 queue presents ordinary
        # drawables when available; the legacy MTLCommandBuffer path remains the
        # fallback (and is still required for transaction-coordinated presents).
        "metal_rust::metal4::CommandQueue::from_ffi_queue(raw_queue)",
        "drawable.present()",
        "command_buffer.presentDrawable(&ProtocolObject::<dyn MTLDrawable>::from_ref(",
    ],
    "third_party/wgpu-hal/src/metal/adapter.rs": ["MTLGPUFamily::Metal4"],
    "crates/sunrise-mod-render/src/render/metal.rs": [
        "Imports a Metal-Rust 2D texture into the game's wgpu Metal device.",
        "texture_from_raw(",
        "metal_rust_facade_device()",
        "new_mtl4_command_queue()",
        ".wait()",
    ],
    "third_party/wgpu-hal/src/metal/device.rs": [
        "metal_rust_facade_device",
        "metal_rust::Device::from_ffi_device",
    ],
}
for relative, needles in checks.items():
    source = (ROOT / relative).read_text()
    missing = [needle for needle in needles if needle not in source]
    if missing:
        raise SystemExit(f"{relative}: expected evidence missing: {missing}")

report = (ROOT / "docs/metal4-runtime-status.md").read_text()
for phrase in (
    "Traditional Metal command buffers",
    "Metal 4 capability detection",
    "standalone Metal 4 submission",
    "Sunrise's regular wgpu queue is",
    "Real Sunrise frame interpolation fixture | Not verified",
):
    if phrase not in report:
        raise SystemExit(f"docs/metal4-runtime-status.md: missing status phrase: {phrase}")

print("Metal 4 runtime status matches the current wgpu and Metal-Rust call paths.")
