# Real audio pilot

One performance of a 30-line scripted HVAC sales visit, read by two people and
recorded on two devices at once: a phone on the table between them, and a second
device in a pocket. A television was on in the next room throughout. Whisper
(`openai/whisper-large-v3-turbo`) transcribes, the published mixed model
(`daltonoscar0/mend-flan-t5-small`) cleans up, and nothing was retrained or
tuned on these recordings.

**The headline: prices went from 1 of 10 to 10 of 10.** Whisper transcribes a
spoken price repair faithfully, which means it writes down both numbers; the
final intended price survived on its own in only 1 of 10 lines. After cleanup,
all 10 were right, on both the close and the far recording. For a sales
transcript that is the number that matters, and it is the one thing in this
pilot with no counterexample.

30 scripted lines, two speakers, one room. 16 carry a self-correction, 10 carry a price, 8 are controls with nothing to fix.

## The table

| | Whisper only (close) | Whisper only (far) | Whisper + Mend (close) | Whisper + Mend (far) | Perfect transcript + Mend |
|---|---|---|---|---|---|
| already resolved by Whisper | 0 of 16 (0.00 [0.00, 0.00]) | 1 of 16 (0.06 [0.00, 0.19]) | 0 of 16 (0.00 [0.00, 0.00]) | 1 of 16 (0.06 [0.00, 0.19]) | 0 of 16 (0.00 [0.00, 0.00]) |
| resolved by Mend | 0 of 16 (0.00 [0.00, 0.00]) | 0 of 16 (0.00 [0.00, 0.00]) | 13 of 16 (0.81 [0.62, 1.00]) | 12 of 16 (0.75 [0.50, 0.94]) | 10 of 16 (0.62 [0.38, 0.88]) |
| still unresolved | 16 of 16 (1.00 [1.00, 1.00]) | 15 of 16 (0.94 [0.81, 1.00]) | 3 of 16 (0.19 [0.00, 0.38]) | 3 of 16 (0.19 [0.00, 0.38]) | 6 of 16 (0.38 [0.12, 0.62]) |
| lost -- Whisper misheard the words | 0 of 16 (0.00 [0.00, 0.00]) | 0 of 16 (0.00 [0.00, 0.00]) | 0 of 16 (0.00 [0.00, 0.00]) | 0 of 16 (0.00 [0.00, 0.00]) | 0 of 16 (0.00 [0.00, 0.00]) |
| **prices correct** | **1 of 10 (0.10 [0.00, 0.30])** | **2 of 10 (0.20 [0.00, 0.50])** | **10 of 10 (1.00 [1.00, 1.00])** | **10 of 10 (1.00 [1.00, 1.00])** | **8 of 10 (0.80 [0.50, 1.00])** |
| good words deleted by Mend | -- | -- | 3 of 250 | 3 of 248 | 3 of 256 |
| &nbsp;&nbsp;of which on the 8 controls | -- | -- | 0 of 79 | 0 of 78 | 0 of 80 |
| lines with any deletion | -- | -- | 2 of 30 (0.07 [0.00, 0.17]) | 2 of 30 (0.07 [0.00, 0.17]) | 2 of 30 (0.07 [0.00, 0.17]) |
| WER, transcript against what was said | 0.067 [0.038, 0.099] | 0.085 [0.054, 0.119] | 0.067 [0.038, 0.099] | 0.085 [0.054, 0.119] | 0.000 [0.000, 0.000] |
| WER, output against what was meant | 0.316 [0.215, 0.439] | 0.309 [0.207, 0.429] | 0.105 [0.052, 0.174] | 0.113 [0.059, 0.181] | 0.078 [0.028, 0.143] |
| exact match | 5 of 30 (0.17 [0.03, 0.30]) | 6 of 30 (0.20 [0.07, 0.37]) | 14 of 30 (0.47 [0.30, 0.63]) | 15 of 30 (0.50 [0.33, 0.67]) | 19 of 30 (0.63 [0.47, 0.80]) |
| `evaluate.repair_resolved` (not the headline) | 0 of 16 (0.00 [0.00, 0.00]) | 0 of 15 (0.00 [0.00, 0.00]) | 9 of 16 (0.56 [0.31, 0.81]) | 8 of 15 (0.53 [0.27, 0.80]) | 9 of 16 (0.56 [0.31, 0.81]) |

Counts are the headline and the bracketed ranges are 95% percentile bootstrap intervals over 2000 resamples of the **lines**. 30 lines cannot support a strong claim about anything, and two systems whose intervals overlap are not separated by this pilot. The bucket intervals here span 0.00 to 0.50.

The last row is what `mend.evaluate.repair_resolved` would have said. It treats any missing gold word as a cleanup failure, so every word Whisper misheard is charged to Mend. The four buckets above it condition on what the recogniser actually delivered; the gap between the two rows is the size of that misattribution.

## Three lines worth reading

### Where Mend helped: L16

```
said   our last quote was fifteen thousand no wait thirteen thousand five hundred
asr    Our last quote was 15,000, no wait, 13,500.
mend   Our last quote was 13,500.
```

This is the whole case for putting a cleanup model behind a recogniser. Whisper
did its job perfectly and the result is still wrong for any downstream use: two
prices, one of them abandoned, and nothing in the text marking which. Mend
removes the abandoned one and keeps the correction. Nine other price lines look
the same.

### Where Mend hurt: L29

```
said   uh i'll leave the paperwork with you and like you can call me whenever
meant  I'll leave the paperwork with you and you can call me whenever.
asr    I'll leave the paperwork with you and like you can call me whenever.
mend   I'll leave the paperwork with you and call me whenever.
```

Mend removed the filler *like* correctly, and took *you can* with it. The
sentence still reads, which is what makes this the dangerous kind of error: the
output is fluent and slightly wrong, and nothing flags it. The same deletion
happens on the perfect-transcript control, so the recogniser is not involved --
this is the over-deletion failure the README has always documented, caught here
on real audio. It is 1 of the 2 lines where Mend deleted anything it should have
kept; L09 lost *I'll* the same way.

### Where Whisper caused the failure: L25

```
said   i can hold this price until the thirtieth no wait the twenty eighth
meant  I can hold this price until the twenty eighth.
asr    I could hold this price until the 13th. No, wait, the 28th.
mend   I could hold this price until the 28th.
```

Two recogniser errors, and the pilot has to charge them correctly. *Can* became
*could*, which no cleanup model can undo because nothing in the text says it is
wrong. More interestingly, *thirtieth* became **13th** -- so the abandoned date
is still in the transcript, wearing a number nobody said. Mend deleted it anyway
and the final date is right, so this counts as resolved by Mend with the
reshaping noted, not as a loss: the mishearing made the line uglier, not
unanswerable. An earlier version of the scorer called this `lost_to_asr`, which
overstated the recogniser's share of the blame.

## What the numbers do and do not support

**Mend resolved 13 of 16 self-corrections on the close recording** and 12 of 16
on the far one. The intervals (0.62-1.00 and 0.50-0.94) overlap heavily, so this
pilot does not separate the two microphones on that metric, and the honest
reading of the far column is "not visibly worse", not "equally good".

**Whisper resolved almost nothing by itself** -- 0 of 16 close, 1 of 16 far. It
transcribes a self-correction as a self-correction. That answers the first
question the pilot was built to ask: a recogniser does not do this job, so
whatever does it has to come after.

**Fillers are the exception, and Whisper is inconsistent about them.** Of 11
scripted filler tokens, it dropped 4 and kept 7, with no evident pattern: *um*
vanished on L01 and L12 but survived on L24. So some filler removal happens
before cleanup sees the text, and it cannot be relied on.

**Over-deletion is low but not zero**: 3 good words across 250, on 2 of 30 lines,
and **0 of 79 on the eight control lines**. The controls were written to use
*like*, *no* and *wait* literally, and none of them was damaged. That is the
result that would have worried me most, and it came out clean.

**The far recording barely suffered.** WER 0.085 against 0.067 -- a pocket and a
table, in the same room, are not very different, and the "muffled, noisy" case
this pilot set out to test was not really achieved. Both recordings heard the
television. A genuinely degraded far field would need more distance or a closed
door.

### Limits

Thirty scripted lines, two speakers, one room, one take. Every interval here is
a third of the scale wide; the counts are the result and the ratios are
decoration. The lines were read from a script, so they have the prosody of
reading rather than of selling -- a real self-correction is faster and less
clearly bounded. The script was written by the same person who wrote the
scorer. And `prices correct` is a generous metric: it asks whether the intended
value is present and the abandoned one absent, not whether the sentence around
them is right.

The one number that is close to safe is 10 of 10 on prices, because it is the
same result on two independent recordings, with a zero-width interval, against a
baseline of 1 of 10.
