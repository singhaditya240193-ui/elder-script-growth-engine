# Elder Script Growth Engine

## v1: render only (nothing is published)
Edge TTS or your own song -> Whisper captions -> HyperFrames animation -> FFmpeg mix -> QC.

Run from iPhone: GitHub > Actions > **Render Short** > Run workflow, then download the `short` artifact.

Add videos in `content/queue.json`. For a song, upload the file and set `"audio": "songs/name.mp3"`;
add `"script"` with the lyrics for exact caption spelling. Only the first 59 seconds are used.
