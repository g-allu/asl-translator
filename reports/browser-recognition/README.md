# Browser recognition measurements

These results describe the first browser version. Later changes to hand detection are in [`../hand-detection`](../hand-detection/README.md).

Measured on 2027-01-01 with an Apple M4 (16 GB), macOS, and headless Chrome 159.
These are dataset and fake-camera results. Nobody has measured live webcam accuracy yet.

| Check | Result |
| --- | --- |
| JavaScript classifier vs Python, same landmarks | 824 samples, largest probability difference 4.32e-6 (limit 1e-3); every letter and accept/reject decision matched; see `classifier-parity.json` |
| Browser vs Python on 1,004 test images | Same decision on all 1,004; see `test-split.json` |
| Files downloaded on the first visit | 21.15 MB, uncompressed |
| Time until the model is ready, local server | 177 ms |
| Time until the model is ready, limited to 20 Mbps and 40 ms latency | 9003 ms; see `live-page-20mbps.json` |
| Frame rate with a hand in view | 15 frames per second (the page limits itself to 15) |
| Recognition time per frame, one hand in view | median 30.9 ms, 95th percentile 31.3 ms; see `live-page.json` |

Commands:

```bash
python -m ml.export_browser_model --full-fixture full.json
ASL_PARITY_FIXTURE=full.json ASL_PARITY_REPORT=reports/browser-recognition/classifier-parity.json \
  node --test frontend/tests/classifier-parity.test.cjs
python -m ml.evaluate_browser --split test --report reports/browser-recognition/test-split.json
python -m ml.evaluate_browser --camera-clip L L.y4m    # contains a dataset image; do not commit
node scripts/browser_check.mjs --video L.y4m --expect L --report reports/browser-recognition/live-page.json
node scripts/browser_check.mjs --mbps 20 --report reports/browser-recognition/live-page-20mbps.json
```
