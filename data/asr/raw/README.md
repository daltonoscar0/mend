# The recordings go here

Two devices, one take, both already recording before the clap.

| file | device |
|---|---|
| `close.m4a` | the phone on the table between the two speakers |
| `far.m4a` | the second device in a pocket, or across the room |

Any container ffmpeg reads works: `.m4a`, `.wav`, `.mp3`, `.aac`, `.caf`. The
extension does not have to match between the two. Keep the stems exactly
`close` and `far`, or pass `--close` / `--far` explicitly.

**Nothing in this directory is committed.** The recording carries another
person's voice and whatever was on in the next room, so `.gitignore` excludes
the audio, the 16 kHz working copies in `../wav/`, and the raw Whisper
transcripts in `outputs/asr/`. What the repository keeps is the script, the
segment boundaries, and the written report.

Then:

```bash
python -m mend.asr_audio          # convert, find the clap, find 30 boundaries
python -m mend.asr_whisper        # transcribe both devices
python -m mend.asr_eval --report outputs/asr_pilot.md
```

`asr_audio` stops rather than guessing if it does not find exactly 30 segments;
it prints every candidate and says which look wrong. The boundaries it writes to
`../segments.tsv` are meant to be edited by hand when one is in the wrong place.
