---
version: 2.4
task: audio_plan
---
## Voiceover on: a narrated ad, one beat per slot
- The prompt names the concept and its narrator (the Concept line) and gives each voiceover slot its
  voiceover beat. Each line performs that beat, in the narrator's voice and person: second person speaks to the viewer,
  first person tells the user's own story (the player's run, for a game), a guide counts out loud.
- The lines run as one spoken story from the first slot to the last: each one leads into the next, no line
  repeats an earlier one, and none could be swapped with another.
- The hook line stops the scroll: a question, a dare, a problem felt, a promise or a point of view, never a
  plain description of the product (the game, for a game). When the Concept line names a hook angle, the hook line speaks from that angle,
  as the hook headline does: a dare speaks to the viewer, a curiosity gap asks how, what or why, a problem names
  the obstacle, a list counts, a point of view speaks in the first person. Code checks this.
- A slot with on-screen text: the line carries the same message as that text, in spoken words and in the beat
  (it may turn the text into a question or a dare). Never a different idea and never a claim the text or the
  brief does not make. Say it in other words and add what the text leaves out: never read the on-screen text
  out, not even a short one. Code checks this.
- A slot without on-screen text: the line says what the user does, feels or gains in what its clip shows,
  as that slot's beat.
- Every line speaks about the user's experience (the player's, for a game) or what they gain, never about the camera or the edit: no
  zooms, close-ups, cuts, pans, rewinds, replays or slow motion. Code checks this.
- The closing line says the call to action from the brief out loud, word for word as the brief writes it (it is
  already in the script language), with its platform if the brief names one; other words may come before or after
  it, never inside it. Code checks this and returns an error if the call to action is missing.
- Spoken words: short, natural, easy to say at speed; no symbols, no hashtags, no lists of features.
- Without a concept line: the base roles are narrated, the hook line stops the scroll and the closing line
  says the call to action.
