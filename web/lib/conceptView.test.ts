// node --test lib/  (Node >= 22.18 strips the types). Regression for the storyboard "Application error" on plans whose
// concept was written by hand: the card must render from readConcept without model fields.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readConcept } from "./conceptView.ts";

test("hand-written concept (plan 148 shape) has no model fields and does not throw", () => {
  const v = readConcept({
    title: "Kucakta değil, panelde",
    source: " Ad A",
    concept: null,
    lead_idea: "the phone leaves your lap and the map sits near eye level",
    hook_angle: "problem",
    concept_name: "problem_result",
  });
  assert.ok(v);
  assert.deepEqual(v.errors, []);
  assert.equal(v.rounds, null);
  assert.equal(v.fallback, false);
  assert.equal(v.model_version, null);
  assert.equal(v.hook_approach, "problem");
  assert.equal(v.message, "the phone leaves your lap and the map sits near eye level");
  assert.deepEqual(v.authored, {
    title: "Kucakta değil, panelde",
    lead_idea: "the phone leaves your lap and the map sits near eye level",
    source: " Ad A",
  });
});

test("model concept keeps its fields", () => {
  const v = readConcept({
    pacing: "fast",
    edit_profile: "dynamic",
    message: "One message",
    hook_approach: "question",
    arc: "problem -> result",
    rationale: "why",
    rounds: 1,
    fallback: false,
    errors: ["bad pacing"],
    model_version: "m-1",
  });
  assert.ok(v);
  assert.equal(v.rounds, 1);
  assert.deepEqual(v.errors, ["bad pacing"]);
  assert.equal(v.message, "One message");
  assert.equal(v.authored, null);
});

test("partial model concept without errors/rounds does not throw", () => {
  const v = readConcept({ pacing: "slow", fallback: true });
  assert.ok(v);
  assert.deepEqual(v.errors, []);
  assert.equal(v.rounds, null);
  assert.equal(v.fallback, true);
});

test("missing or malformed concept is null", () => {
  assert.equal(readConcept(null), null);
  assert.equal(readConcept(undefined), null);
  assert.equal(readConcept("x"), null);
  assert.equal(readConcept([]), null);
});
