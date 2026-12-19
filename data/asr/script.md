# Reading script — in-home HVAC sales visit

**30 lines. Read the big text exactly as written, including every "um", "no wait"
and "sorry".** Those are the whole point; a line read tidily is a line lost.

**Leave about two seconds of silence between lines.** The segmenter finds the
boundaries from those gaps and will not guess if it cannot.

**Start with one loud clap**, before line 1, with both devices already recording.
That clap is the only thing tying the two recordings together.

* **REP** and **HOME** alternate. Each reads only their own lines.
* Do not correct a fluffed line mid-take — pause, and read the whole line again.
  Note which lines you re-read; the pilot needs to know.
* Normal speaking voice, normal pace. Do not slow down for the microphone.

---

### L01 · REP

# um thanks for having me out this morning

---

### L02 · HOME

# it's been running like a freight train all week

---

### L03 · REP

# so for the whole system you're looking at ten thousand no wait twelve thousand

---

### L04 · HOME

# it's the upstairs bedrooms sorry the downstairs ones that never warm up

---

### L05 · REP

# the furnace alone is four thousand eight hundred i mean four thousand two hundred

---

### L06 · HOME

# uh we've been in this house a long time now you know

---

### L07 · REP

# that model sounds like a fridge humming no louder than that

---

### L08 · HOME

# we paid ninety sorry a hundred and ten dollars a month last winter

---

### L09 · REP

# i'll send the quote by email no wait by text tonight

---

### L10 · HOME

# no wait until spring he keeps telling me

---

### L11 · REP

# the rebate is seven hundred no eight hundred and fifty if you go before june

---

### L12 · HOME

# the old unit is um pretty loud when it kicks on

---

### L13 · REP

# with financing that's two hundred and ten a month i mean two hundred and forty a month

---

### L14 · HOME

# the thermostat upstairs is broken sorry it's the one in the hallway that's broken

---

### L15 · REP

# i can wait while you look at the numbers there's no rush

---

### L16 · HOME

# our last quote was fifteen thousand no wait thirteen thousand five hundred

---

### L17 · REP

# you know most folks uh end up going with the middle option

---

### L18 · HOME

# we don't want anything like what the neighbors put in

---

### L19 · REP

# the warranty covers you for five years sorry ten years on parts

---

### L20 · HOME

# could we pay by check i mean could we pay by card

---

### L21 · REP

# the efficiency rating on that one is ninety two percent no ninety six percent

---

### L22 · HOME

# so no pressure but we do need it done before it gets cold

---

### L23 · REP

# we'd run the new line through the garage i mean through the basement

---

### L24 · HOME

# um i'd want to talk it over with my husband first

---

### L25 · REP

# i can hold this price until the thirtieth no wait the twenty eighth

---

### L26 · HOME

# no that's actually less than i expected

---

### L27 · REP

# i'll put you down for the standard filter sorry the allergy filter

---

### L28 · HOME

# we can put down three thousand no wait make it two thousand five hundred up front

---

### L29 · REP

# uh i'll leave the paperwork with you like and you can call me

---

### L30 · HOME

# we'll wait to hear from you then thanks for coming out

---


## After the take

Stop both recordings, then:

* phone from the table  -> `data/asr/raw/close.<ext>`
* device from the pocket -> `data/asr/raw/far.<ext>`

Any format ffmpeg reads is fine (`.m4a`, `.wav`, `.mp3`). Nothing in
`data/asr/raw/` is committed.
