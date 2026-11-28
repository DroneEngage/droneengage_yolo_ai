# 02 — Detection sources

`de_ai` has three compile-time source modes. CMake options in
`CMakeLists.txt` pick one:

| Option | Default | Source | Video pass-through |
|---|---|---|---|
| `HAILO_AI_DETECTION` | ON | On-device Hailo-8L NPU | yes |
| `UDP_AI_DETECTION` | OFF | UDP datagrams from an external detector | no |
| `TEST_MODE_NO_HAILO_LINK` | OFF | Same code as Hailo, no `-lhailort` link | yes |

`UDP_AI_DETECTION` and `TEST_MODE_NO_HAILO_LINK` compile out
`yolo_ai.cpp` entirely (`#ifndef UDP_AI_DETECTION` wraps the file).

## Hailo path (default)

`CYOLOAI::run()` owns the loop:

1. `VDevice::create()` → `create_infer_model(model_path)` →
   `configure()` → `create_bindings()`.
2. NMS thresholds are pushed into the HEF model itself:
   `set_nms_score_threshold(0.5)`, `set_nms_iou_threshold(0.45)` — the
   chip returns already-filtered boxes.
3. `cv::VideoCapture` opens `source_video_device` with `cv::CAP_V4L2`,
   30 fps, MJPG fourcc.
4. The output `v4l2loopback` device is opened `O_WRONLY|O_NONBLOCK` and
   configured `V4L2_PIX_FMT_YUV420` at the camera's own resolution.
5. The loop captures → resizes → infers (async, `job.wait(1s)`) →
   parses NMS output → writes I420 to the loopback.

Requires `hailofw` + `hailort` and a `.hef` model (repo ships
`yolov8s.hef`, YOLOv8s compiled for Hailo8L).

## UDP path (`UDP_AI_DETECTION`)

`CUDP_AI_Receiver` binds `INADDR_ANY:external_ai_feed_port` (default
12347) and runs a receive thread. Each datagram is parsed by
`parseDetection` into `ParsedDetection`:

```
u32  start delimiter 0xDDCCBBAA
f64  x, y          top-left, normalized
f64  width, height normalized
u8   name_len
u8[] name          class label from the sender
u32  category      class id
f32  confidence
```

The sender is the DE fork of `rpicam-apps` — its IMX500 postprocessor
emits one datagram per detection (see
github.com/raspberrypi/rpicam-apps/pull/851). Each parsed detection goes
to `CYOLOAI_Main::onReceive`, which builds the same best-box JSON the
Hailo path produces (`yoloBestBoxJson` with the sender's class name) and
forwards overlay shapes when `de_camera_draw` is on.

In this build there is no camera open and no video write — the module
is a pure detection relay. `SEARCH`/`DISABLE`/`ENABLE` still drive the
status state machine but there is nothing to pause locally.

## Test mode (`TEST_MODE_NO_HAILO_LINK`)

`build.sh` passes this ON by default so the module compiles on hosts
without `libhailort`. The `run()` loop still opens the camera and
writes frames to the loopback; the inference calls are `#ifdef`ed out,
so no detections are ever produced. Useful for pipeline/bring-up work
on a laptop — the version banner prints "NO HAILO ACCESS — VIRTUAL
CALLS ONLY".

## Choosing the build

```bash
./build.sh                                   # test mode (no Hailo), DEBUG
./build.sh RELEASE                           # test mode, release
./build_imx500.sh                            # UDP_AI_DETECTION=ON
cmake -DTEST_MODE_NO_HAILO_LINK=OFF ..       # real Hailo build
./build_release.sh                           # release variant
```

Next: [03_frame_loop.md](03_frame_loop.md)
