// Contract between lib/issueGuide.ts and the backend's English rule messages: the Turkish templates parse parameters
// (category, brand, seconds, slot numbers) out of these messages, so a wording change in rules.py / claim_check.py
// must fail here instead of silently falling back to a generic Turkish title. Skipped when the backend tree is absent.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { GUIDED_RULES } from "./issueGuide.ts";

const P4 = new URL("../../backend/app/p4_planning/", import.meta.url);
const have = existsSync(new URL("rules.py", P4));
const src = (f: string) => readFileSync(new URL(f, P4), "utf8");

// Source fragments (each on one literal line of the f-string) that the template regexes rely on.
const ANCHORS: Record<string, [string, string[]]> = {
  n13_category_by: ["rules.py", ["the category '{cat.get('phrase')}'", "must be in a headline that starts by", "the first headline naming it starts at {first:.2f} s"]],
  n13_brand_by: ["rules.py", ["the brand '{comp.get('brand')}' must be spoken or in a headline by {by:g} s", '(("shown", shown), ("spoken", spoken))', '{k} at {v:.2f} s']],
  text_reading_time: ["rules.py", ["on-screen text '{text}' has {len(text)} characters and needs {w.need:.2f} s", "but is fully readable"]],
  text_breath: ["rules.py", ["s between their headlines (at"]],
  text_coverage: ["rules.py", ['f"no headline from {a:.2f} to {b:.2f} s']],
  text_on_word: ["rules.py", ["its spoken keyword '{ow.get('word')}' comes at {ow['start']:.2f} s"]],
  headline_length: ["rules.py", ["a headline is a keyword of at most", "{hr['max_words']} words and {hr['max_chars']} characters"]],
  concept_beat_text: ["rules.py", ['f"sequence {seq + 1} ({beat}): no headline carries this beat']],
  concept_numbered: ["rules.py", ["its headline must start with '{n}'"]],
  hook_in_use: ["rules.py", ["the first {rule['head_sec']:g} s show the product in use for {got:.2f} s (at least"]],
  still_window: ["rules.py", ["the window holds still for {s.still_sec:.1f} s (at most"]],
  check_clip_twice: ["rules.py", ['f"clip {clip_id} is used {n} times"']],
  check_role_score: ["rules.py", ["role score {s.role_score:.2f} < {pc['min_role_score']:g}"]],
  check_total: ["rules.py", ['f"total {total:.2f} s is outside {target_sec:g} s ± {tol:.0%}"']],
  check_slot_range: ["rules.py", ["lasts {s.length:.2f} s, template range {s.min_sec:.2f}–{s.max_sec:.2f} s"]],
  edit_coverage: ["rules.py", ['f"only {share:.0%} of the slots carry a treatment', "{ec_cfg['min_share']:.0%}); slots"]],
  editor_screen_hold: ["rules.py", ["one unchanged screen for {hold:.2f} s (> {p5['max_hold_sec']:g} s)"]],
  r9_claim: ["rules.py", ["on-screen text contains claim term(s) {hit}"]],
  claim_check: ["claim_check.py", ["f\"{ln.where()}: '{a['span']}' {say} more than the verified facts state"]],
};

test("the rules.py / claim_check.py message wording the Turkish templates parse is unchanged", { skip: !have }, () => {
  for (const [rule, [file, frags]] of Object.entries(ANCHORS)) {
    const text = src(file);
    for (const f of frags) assert.ok(text.includes(f), `${rule}: '${f}' no longer in ${file}; update lib/issueGuide.ts and this anchor`);
  }
});

test("every rule key raised in rules.py has a Turkish template", { skip: !have }, () => {
  const keys = new Set([...src("rules.py").matchAll(/rule="([a-z0-9_]+)"/g)].map((m) => m[1]));
  const missing = [...keys].filter((k) => !GUIDED_RULES.includes(k));
  assert.deepEqual(missing, [], `rules without a template in lib/issueGuide.ts: ${missing.join(", ")}`);
});
