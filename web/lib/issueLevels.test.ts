import { test } from "node:test";
import assert from "node:assert/strict";
import { adviceLabel, FALLBACK_LEVELS, isBlocking, plural, readIssueLevels, splitIssues } from "./issueLevels.ts";
import { computePlanSteps } from "./planSteps.ts";

// The selection.json issue_levels item as GET /settings/selection returns it.
const doc = {
  items: {
    issue_levels: {
      value: {
        blocking: ["error"],
        retried: ["error", "advisory_retry"],
        labels: { error: "hata", advisory_retry: "öneri", warning: "öneri", info: "bilgi" },
      },
    },
  },
};

test("blocking set and labels come from the settings document", () => {
  const lv = readIssueLevels(doc);
  assert.equal(lv.fromSettings, true);
  assert.equal(isBlocking("error", lv), true);
  assert.equal(isBlocking("advisory_retry", lv), false);
  assert.equal(lv.labels.advisory_retry, "öneri");
  // a later decision that makes another level blocking needs no panel change
  const strict = readIssueLevels({ items: { issue_levels: { value: { blocking: ["error", "advisory_retry"], labels: {} } } } });
  assert.equal(isBlocking("advisory_retry", strict), true);
});

test("advisory_retry and warning are one recommendation group; info apart; only error blocks", () => {
  const lv = readIssueLevels(doc);
  const s = splitIssues(
    [{ level: "error" }, { level: "advisory_retry" }, { level: "warning" }, { level: "info" }, { level: "advisory_retry" }],
    lv,
  );
  assert.equal(s.blocking.length, 1);
  assert.equal(s.advice.length, 3);
  assert.equal(s.info.length, 1);
  assert.equal(adviceLabel(s.advice.map((i) => i.level), lv), "öneri");
  assert.equal(plural("öneri"), "öneriler");
  assert.equal(plural("hata"), "hatalar");
});

test("missing or malformed settings fall back to 'error' blocking", () => {
  assert.equal(readIssueLevels(null), FALLBACK_LEVELS);
  assert.equal(readIssueLevels({ items: { issue_levels: { value: { blocking: "error" } } } }), FALLBACK_LEVELS);
});

test("plan steps: advisory_retry never blocks approval", () => {
  const lv = readIssueLevels(doc);
  const p = { plan_id: 1, planning_status: "ready", status: "draft", issues: [{ level: "advisory_retry" }, { level: "warning" }], render: null, creatives: [] };
  const { steps } = computePlanSteps(p, { status: "ready" }, lv);
  assert.equal(steps[1].state, "done");
  assert.equal(steps[1].detail, "Hata yok · 2 öneri");
  assert.equal(steps.find((x) => x.key === "approve")?.state, "current");
});
