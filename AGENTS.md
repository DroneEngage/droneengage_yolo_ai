# AGENTS.md — droneengage_yolo_ai_obs

DroneEngage YOLO AI detector (`de_ai`, binary `de_ai_tracker.so`) — this
repo was renamed from `droneengage_yolo_ai`. YOLOv8 inference on a
Raspberry Pi 5 with a Hailo8L TPU, or via a UDP-AI source (e.g. IMX500).
C++17.

## Quickstart

    ./build.sh                 # DEBUG -> bin/de_ai_tracker.so
    ./build_imx500.sh          # IMX500 / UDP-AI source variant

## Index — `.agents/wiki/`

| File | What it covers |
|---|---|
| [`agents_overview.md`](.agents/wiki/agents_overview.md) | build/CMake options (HAILO/UDP_AI/TEST_MODE), deps, config, source layout |

See `../AGENTS.md` for the virtual video device pipeline contract and
`de_common` vendoring.
