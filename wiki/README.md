# de_ai — module wiki

`de_ai` (binary `de_ai_tracker.so`) is the DroneEngage AI object-detection
module for the Raspberry Pi 5. It detects objects in a camera feed and
reports them on the `de_comm` databus and, optionally, as on-video
overlays drawn by `de_camera`.

Two detection sources, selected at build time:

- **Hailo-8L** (default): local YOLOv8 inference on the Hailo NPU. The
  module reads a real camera, runs the model, and passes the frames
  through to a `v4l2loopback` device.
- **UDP feed** (`UDP_AI_DETECTION`): an external detector (e.g. the
  IMX500 `rpicam-apps` DE postprocessor) sends detections over UDP; no
  video passes through this module.

## Documents

| File | Topic |
|---|---|
| [01_overview.md](01_overview.md) | Purpose, role in the pipeline, source layout |
| [02_detection_sources.md](02_detection_sources.md) | Hailo vs UDP/IMX500 vs test-mode builds |
| [03_frame_loop.md](03_frame_loop.md) | `CYOLOAI::run()` step by step: capture, infer, NMS, best-box, write |
| [04_messages.md](04_messages.md) | Message contract: 1076/1077/6539, removed 1078, UDP wire format |
| [05_overlay.md](05_overlay.md) | `de_camera_draw`: shapes 9300/9350, overlay target `t` |
| [06_config.md](06_config.md) | Config fields in `de_ai_tracker.config.module.json` |
| [07_build_and_test.md](07_build_and_test.md) | Build scripts, CMake options, the best-box unit test |
| [messages-documentation.md](messages-documentation.md) | Legacy detailed message reference (kept, partially superseded by 04) |

## Diagrams

| File | Shows |
|---|---|
| [diagrams/overview.svg](diagrams/overview.svg) | de_ai between the camera, v4l2loopback, de_camera and the bus |
| [diagrams/frame_loop.svg](diagrams/frame_loop.svg) | One pass of `CYOLOAI::run()` |
| [diagrams/messages.svg](diagrams/messages.svg) | Bus messages in/out plus the UDP detection feed |

## Status note

This repo is kept for reference. The successor is `de_perceive` in
`droneengage_yolo_ai_generic` — the Hailo path became its `"hailo"`
backend and the UDP path its `"imx500_udp"` backend.
