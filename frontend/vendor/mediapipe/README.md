# Vendored MediaPipe files

These files are served from this site so the page never contacts another host.

| File | Source |
| --- | --- |
| `vision_bundle.mjs`, `vision_wasm_internal.js`, `vision_wasm_internal.wasm` | npm package `@mediapipe/tasks-vision` 0.10.35, unmodified |
| `hand_landmarker.task` | Copy of `ml/data/models/hand_landmarker.task` (Google's hand landmarker, float16, version 1) |
| `LICENSE` | Apache License 2.0, from the MediaPipe project |

Package integrity:
`sha512-HOvadwVRE6JC+45nyYhmnywnr5h/J8KZvOeUNVOG9q/0875pZgItznFB9bRTvLc264YSJqiZ1NsIpCStJw/egg==`

**Do not upgrade to 1.0.0 or later without checking the code.** Those releases send usage
metrics to `odml.pa.googleapis.com`. 0.10.35 is the last release without that client, and
`frontend/tests/vendor.test.cjs` fails if it comes back.

SHA-256:

```text
fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  hand_landmarker.task
55d7ab624fbb70dcc5adc4ae6d7ea9cfcb569139d3dbfbf2b1deafcb966bc0fe  vision_bundle.mjs
e7fd9858e8e8f221d9b96eddc11f8e077f263e0b7bbd79d3cbe882b134274f8c  vision_wasm_internal.js
6a5c64584c2ab61c763b6e204afbdbc7ce1caf7f5216187322bca8df94f646bc  vision_wasm_internal.wasm
```
