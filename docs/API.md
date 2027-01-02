# Flask API

This is the earlier server version of the recognizer, from the team's course project. The page no longer calls it: recognition now runs in the browser. It stays as a working, tested API, and the same server also serves the page at `/`.

It recognizes one still letter per image, for the 24 letters without movement (not J or Z).

## GET /api/health

A ready model returns HTTP 200. `letters` lists all 24 letters, shortened here:

```json
{"ready": true, "letters": ["A", "B", "C"], "threshold": 0.55}
```

If the model cannot load, the answer is HTTP 503 with `ready: false` and an `error`. The page still works.

## POST /api/predict

Send a JPEG or PNG in the multipart field `file`. Use `curl.exe` on Windows.

```bash
curl -F "file=@sign.jpg" http://localhost:5001/api/predict
```

```json
{"status": "recognized", "letter": "A", "confidence": 0.91}
```

The other statuses with HTTP 200 are `uncertain`, `no_hand`, `multiple_hands`, and `invalid_landmarks`. Their `letter` is null. Images are read in memory and not saved.

| HTTP status | Meaning |
| --- | --- |
| 400 | Missing, empty, or unreadable image |
| 413 | Request over 2 MiB, or image over four million pixels |
| 415 | Not a JPEG or PNG |
| 503 | Model unavailable |
| 500 | Unexpected failure |

Errors are JSON with an `error` message.

## Transcript

Each browser has its own transcript, kept in a signed session cookie and limited to 2,000 characters. Set `FLASK_SECRET_KEY` to keep transcripts after the server restarts.

| Route | Input | Result |
| --- | --- | --- |
| `GET /api/transcript` | none | The transcript |
| `POST /api/add-letter` | JSON `{"letter": "A"}` | Adds one letter A to Z, in upper case |
| `POST /api/add-space` | none | Adds a space, unless the text is empty or ends with one |
| `POST /api/delete-last` | none | Removes the last character |
| `POST /api/reset` | none | Clears the transcript |

Each returns `{"transcript": "..."}`. A wrong letter gives HTTP 400, and a full transcript gives 413.
