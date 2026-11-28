# 04 — Messages

![messages](diagrams/messages.svg)

The parser is `CYOLOAI_Parser` (`yolo_ai_parser.cpp`); senders live in
`CYOLOAI_Facade` (`yolo_ai_facade.cpp`). Wire fields stay short (`a`,
`i`, `c`, `t`, `s`) per the workspace convention.

## Inbound

### `TYPE_AndruavMessage_AI_Recognition_ACTION` (1076)

`cmd.a` picks the action:

| `a` | Action | Effect |
|---|---|---|
| 1 | `SEARCH` | `cmd.i` = array of class indices to track → `startTrackingObjects`: loads the allowed-class set and starts inference. Ignored while status is `DISABLED` (hard gate in `CYOLOAI_Main`). |
| 2 | `DISABLE` | `pause()`: stops inference, clears overlay shapes, status → `DISABLED` |
| 3 | `ENABLE` | Arms the module: status → `ENABLED`, ACK sent. Does not start inference by itself — a `SEARCH` still needed. |
| 4 | `CLASS_LIST` | Replies with the configured `class_names` |

### `TYPE_AndruavMessage_RemoteExecute` (1005)

`parseRemoteExecute` validates `cmd.C` but implements no commands —
placeholder only.

## Outbound

### `TYPE_AndruavMessage_AI_Recognition_STATUS` (1077)

```json
{"a": <status>}                    // status edge
{"a": 4, "c": ["person", ...]}     // CLASS_LIST reply
```

| `a` | Meaning | Emitted when |
|---|---|---|
| 0 | `LOST` | first frame with no allowed detection |
| 1 | `DETECTED` | first frame with ≥1 allowed detection |
| 2 | `ENABLED` | ENABLE action ACK; also after `detect()` starts |
| 3 | `DISABLED` | DISABLE/pause/stop |
| 4 | `CLASS_LIST` | reply to action 4 |

`LOST`/`DETECTED` are edges — the module does not re-send them every
frame (`m_object_found` flip only).

### `TYPE_AndruavMessage_CAMERA_OVERLAY_ACTION` (6539)

Sent only when `de_camera_draw` is true — batched `SET_SHAPE` per
update, `REMOVE_SHAPE` for disappeared ids. Intermodule (`"uv"`).
Full detail: [05_overlay.md](05_overlay.md).

### Removed: `TargetLocation` (1078)

**Stale-doc warning:** `messages-documentation.md` still describes 1078
as a live output. It is not. `sendTrackingTargetsLocation` and
`sendTrackingBestTargetsLocation` are no-ops — the type was removed
from `de_common` with the observation contract. Detection geometry no
longer rides the bus from this module; it reaches viewers only through
6539 overlay shapes, and the best box is carried in the internal
`b` JSON (`{"x","y","w","h","conf","class_id","class_name"}`) between
`CYOLOAI` → `CYOLOAI_Main`.

## UDP feed (UDP_AI_DETECTION build)

Not a databus message — a raw datagram on `external_ai_feed_port`:

```
u32  0xDDCCBBAA
f64  x | f64 y | f64 w | f64 h      (normalized)
u8   name_len | u8[name_len] name
u32  category | f32 confidence
```

One datagram per detection. Malformed packets (short buffer, bad
delimiter, truncated name) are logged and dropped.
