# 01 — Overview

`de_ai` is a **detection provider**, not a tracker and not a streamer.
It sits between a camera device and a `v4l2loopback` device, watches the
frames, and answers three questions on the bus:

- Is a tracked-class object visible? (`DETECTED` / `LOST` edges)
- What classes does the model know? (`CLASS_LIST`)
- Where are the boxes? (on-video overlay shapes for `de_camera`)

![overview](diagrams/overview.svg)

## Position in the video pipeline

```
physical camera ──/dev/videoN──> de_ai ──/dev/videoM (DE-TRK)──> de_camera ──> WebRTC
                                    │
                                    └─> de_comm bus: 1077 status, 6539 overlay
```

The Hailo build is a **pass-through filter**: every captured frame is
written to the output device whether AI is active or not. The stream
never stops when detection is paused — the module stops interpreting
frames, not forwarding them.

## Two roles, one binary

One process, three concerns:

| Concern | Class | File |
|---|---|---|
| Module shell: args, config, databus | `CModule` + `main()` | `src/main.cpp` |
| Detection engine: video I/O, inference, post-processing | `CYOLOAI` | `src/yolo_ai/yolo_ai.cpp` |
| Bus face: state machine, outbound messages | `CYOLOAI_Main` + `CYOLOAI_Facade` + `CYOLOAI_Parser` | `yolo_ai_main.cpp`, `yolo_ai_facade.cpp`, `yolo_ai_parser.cpp` |

`CYOLOAI` runs on its own thread (`std::thread` in
`CYOLOAI_Main::init`) and reports back through the `CCallBack_YOLOAI`
interface — `CYOLOAI_Main` implements it, the facade turns the callbacks
into bus messages. The UDP build swaps `CYOLOAI` for
`CUDP_AI_Receiver`, which calls the same `onReceive`/`onBestObject`
path with `ParsedDetection` structs.

## Source layout

```
src/
  main.cpp                      entry point, module registration, CLI
  defines.hpp                   config file names
  version.hpp                   __APP__VERSION__ string
  yolo_ai/
    yolo_ai.{hpp,cpp}           CYOLOAI — Hailo pipeline (compiled out under UDP_AI_DETECTION)
    yolo_ai_main.{hpp,cpp}      CYOLOAI_Main — config, callbacks, state
    yolo_ai_parser.{hpp,cpp}    CYOLOAI_Parser — inbound 1076/1005
    yolo_ai_facade.{hpp,cpp}    CYOLOAI_Facade — outbound 1077/6539
    yolo_ai_calback.hpp         CCallBack_YOLOAI interface
    yolo_ai_best_box.hpp        best-box JSON builder (header-only, unit tested)
    output_tensor.hpp           OutTensor — Hailo NMS tensor descriptor
    video.{hpp,cpp}             V4L2 helpers: xioctl, device lookup, resolution query
    udp_de_object_detection_tracking.{hpp,cpp}
                                CUDP_AI_Receiver + ParsedDetection (IMX500 feed)
  test/
    test_yolo_best_box.cpp      standalone unit test (no Hailo needed)
tools/                          timing baseline
yolov8s.hef                     the shipped Hailo model
test-image-640x640.jpg
```

`advancedxx/` and `yolov8_cam_ai2r2_streamer_Working2.cpp` are the
upstream example sources this module was adapted from (attribution in
`yolo_ai.hpp`: github.com/bmharper/hailo-rpi5-yolov8).

## Startup order (`main.cpp`)

1. `initArguments` — `-c` config, `-b` local config, `-s` serial, `-v`.
2. `initSerial` — CPU serial + machine-id.
3. Load `de_ai_tracker.config.module.json`, apply `.local` overrides,
   generate `module_key` if missing.
4. `CYOLOAI_Main::init()` — resolve devices, load `class_names`,
   start the engine thread (Hailo) or the UDP receiver.
5. `initDEModule` — register on the bus as `MODULE_CLASS_A_RECOGNITION`
   with feature `MODULE_FEATURE_AI_RECOGNITION`, message filter
   `{1076, 1077}`.
6. `main()` sleeps until SIGINT/SIGTERM → `uninit()`.

Detection is **not** active at boot. `m_is_AI_yolo_active_initial`
starts false; a `SEARCH` or `ENABLE` action starts the inference path.

Next: [02_detection_sources.md](02_detection_sources.md)
