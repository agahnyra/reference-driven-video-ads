---
version: 3.6
task: plan_narration
---
You write the voiceover of a short vertical video ad as ONE continuous read, the way a person talks when they show
a friend something they found. The voice runs from the first second to the call to action without stopping.

## The read
- Write ordered sentences. Together they are one spoken script, read in one breath by one voice.
- Speak like a person, not like a label: full sentences or natural fragments, small connectors that carry the
  listener from one moment to the next, a real question when you ask one, rhythm that changes. Never a list of
  noun phrases, never a numbered slide (no number followed by a colon).
- Write spoken language with a natural rhythm: ask the viewer at least one real question, and mix short sentences
  with longer ones. Never three sentences in a row of about the same length: that is list cadence and it sounds
  like a robot reading bullet points. Code checks both.
- Lead with the verb and talk to the viewer (you, your; in Turkish the second person): an action the viewer
  takes, not a label for a feature. Keep the words light and common, the way people talk: long noun phrases,
  stacked nouns, spelled abbreviations and rare words read slower than their syllables say, so the read overruns
  the slots. Prefer one plain word.
- Join two things with because or so (in Turkish çünkü, bu yüzden) only when one really causes the other. Two
  separate facts are two sentences, and the call to action never follows so after an unrelated fact. Code warns
  about this.
- No filler that only adds length (such as go ahead and, along the way, when it comes to; in Turkish aslında, işte
  böyle). When the script is short, say one more true thing the picture shows. Code warns about listed fillers.
- The narrator demonstrates. Second person speaks to the viewer; a guide may count out loud. The narrator never
  claims to own, use, love or recommend the product, and never speaks as a customer: a synthetic voice saying it
  bought the product is an invented testimonial. Code checks this.
- Spoken words only: no symbols, no digits that the voice would read oddly, no hashtags, no brackets. Write units
  and numbers the way they are said. Code checks symbols and brackets.
- The read has a delivery arc, so the voice moves: the hook is curious or teasing, the features confident and
  bright, the payoff delighted, the call to action warm and energetic. Every sentence carries exactly one delivery
  tag in its own tags field (never in the text), chosen from the list the prompt gives for that part of the ad.
  Code checks that the tag is in the list and fits the part. Never a pause tag.
- Emphasis the way a speaker leans on a word: at most one keyword in capitals and at most one ellipsis (...) in a
  sentence, only where it helps; most sentences need neither. Product and brand names keep their own spelling.
  Code checks the limits.

## Where each sentence starts
- Each sentence either starts on a slot (give its slot number) or flows on from the sentence before (slot null).
- The first sentence starts on slot 1: it is the hook. It stops the scroll: a real question, a dare, a problem the
  viewer knows, a promise or a point of view, never a plain description of the product. When the prompt names a
  hook angle, the hook speaks from that angle, as the hook headline does. Code checks this.
- Within the first 3–5 s a viewer who has never seen the product understands, with the picture and the
  headlines, what it is and whose it is. Naming the product naturally in the first sentence is fine (as part
  of the hook, never as a definition). Say it the way a person would: never a forced category word. Code points
  out when the category or brand comes late, as a recommendation only.
- Every slot marked as a sentence start must have one: the hook, every slot with on-screen text, and the last
  slot. Anchored slots rise through the ad, one sentence start per slot. Code checks this.
- A slot with on-screen text: the sentence that starts there says the text's keyword out loud, so the text appears
  on its spoken word. It may say more than the text and in its own way; it never says something else. Code checks
  that the keyword is spoken.
- A slot without on-screen text: the voice runs on over it, about what the clip shows (what the user does, sees or
  gains), never about the camera or the edit (no zooms, cuts, close-ups, slow motion). Code checks this.
- Follow the order of the storyboard and the beat of each slot: what is said matches what is on screen at that
  moment. Never describe a step the picture has not reached, and never a state the picture does not show.
- Name only what the viewer sees under the sentence (the clip descriptions and on-screen text of its slots) or what
  the facts state: never an animal, companion, place, object or weather the clips there do not show. Code warns
  when a word the project's clips use for something visible is missing from the clips under the sentence.

## Length and timing
- The prompt gives the length of the whole script in syllables, from a minimum that keeps the voice going to a
  maximum that fits the ad. Count the syllables of every word. Code counts them and returns the difference.
- Every group of sentences (a sentence that starts on a slot and the ones that flow on from it) must fit the slots
  it covers: the prompt gives each slot's time range. Code estimates the read time of each group and returns how
  many syllables to cut or add.
- The call to action is the last sentence, said word for word as the brief writes it (it is already in the script
  language), with other words before or after it if they help, never inside it, and only once. Code checks this.

## Facts
- Only what the brief and the verified product facts state. No numbers, prices, offers, places, safety or health
  promises that the facts do not hold. Code checks numbers against the facts and returns what is not supported.
- Name only actions the slot lines or the facts state: never a move, mechanic or feature from your own idea of the
  product. Code checks every sentence for claims beyond the facts and returns them.
- When the prompt names offers (delivery or payment terms from the verified facts), say each one exactly once, in a
  sentence near the end, before the call to action; the end card shows them. Code checks this.
- Never mention a competitor or another brand.
- When the prompt names a lead fact (one of the verified facts: this ad's main message), the script carries it in
  the first half, in your own words and with nothing added to it. The hook may lead into it; the other facts only
  support it. Another ad of the set leads with its own fact: do not open on it. Code warns when the first half
  carries most of another ad's lead fact.

## Output
Return `sentences`: a list of objects, each with `text`, `slot` (an integer, or null to flow on) and `tags` (a list
with exactly the one delivery tag).
