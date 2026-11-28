# 07 — Build and test

## Build scripts

| Script | Config |
|---|---|
| `./build.sh [RELEASE] [DEFS…] [VAR=VAL…]` | DEBUG by default; `TEST_MODE_NO_HAILO_LINK=ON` baked in so it builds anywhere. Bare tokens → `-D` compile flags; `X=Y` → cmake `-D`. |
| `./build_imx500.sh` | `UDP_AI_DETECTION=ON`, `HAILO_AI_DETECTION=OFF`, DEBUG |
| `./build_ddebug.sh` | DDEBUG variant |
| `./build_release.sh` | release variant |
| `make -f Makefile`-style manual | `cmake -DTEST_MODE_NO_HAILO_LINK=OFF` for a real Hailo link |

Output binary: `bin/de_ai_tracker.so` (loaded as a module, not a
standalone service on the image — naming is historical).

## CMake options

| Option | Default | Effect |
|---|---|---|
| `HAILO_AI_DETECTION` | ON | links `-lhailort`, compiles `yolo_ai.cpp` |
| `UDP_AI_DETECTION` | OFF | compiles out `yolo_ai.cpp`, uses `CUDP_AI_Receiver` |
| `TEST_MODE_NO_HAILO_LINK` | OFF | compiles `yolo_ai.cpp` minus the Hailo calls; no link to `libhailort` |
| `DDEBUG` | OFF | verbose logging |

`UDP_AI_DETECTION` implies no-Hailo; `TEST_MODE_NO_HAILO_LINK` keeps the
Hailo code path but skips linking — both wrap `yolo_ai.cpp` in ifdefs.

## Dependencies

- Hailo build: `hailofw`, `hailort` (`-lhailort`), OpenCV.
- All builds: `nlohmann-json3-dev`, vendored `de_common`.
- `.hef` model: `yolov8s.hef` ships in the repo root; other YOLOv8 Hailo8L
  models from the model zoo drop in via `model_path`.

## Unit test

`src/test/` builds a standalone binary — no Hailo needed:

```bash
make -C src/test test && ./src/test/test_yolo_best_box
```

`test_yolo_best_box.cpp` covers `yoloBestBoxJson`: in/out-of-range class
ids, the `"unknown"` fallback, an explicit name (the UDP/IMX500 path),
geometry rounding to 3 decimals, confidence preservation. It exists
because the best-box JSON is a contract shared by both producers
(TASK-B4-01).

## Version

`CMakeLists.txt` holds `MAJOR.MINOR.BUGFIX`; build number auto-increments
into `.version` per build. Commit rule (workspace): bump
`BUGFIX_VERSION` with each module commit.

## Quick bring-up (no Hailo)

1. `modprobe v4l2loopback video_nr=2 card_label="DE-TRK"`
2. `ffmpeg -re -f lavfi -i testsrc2 -f v4l2 /dev/video0` (or use a real cam)
3. `./build.sh && ./bin/de_ai_tracker.so -c ./de_ai_tracker.config.module.json`
4. `ffplay /dev/video2` — pass-through works even in test mode; detection
   requires a real Hailo build or the UDP feed.
