import { test } from "node:test";
import assert from "node:assert/strict";
import { computePlanSteps, type PlanStepInput } from "./planSteps.ts";

const base: PlanStepInput = { plan_id: 172, planning_status: "ready", status: "draft", issues: [], render: null, creatives: [] };

test("while planning, the next step is this plan's planning, never another plan's video", () => {
  const { steps, next } = computePlanSteps({ ...base, planning_status: "planning" }, null);
  assert.equal(next?.key, "planning");
  assert.equal(next?.state, "busy");
  assert.equal(steps.find((s) => s.key === "review")?.state, "blocked");
  assert.ok(steps.every((s) => !s.action?.href.startsWith("/creatives/")));
});

test("errors block approval and make 'fix errors' the next step", () => {
  const { steps, next } = computePlanSteps({ ...base, issues: [{ level: "error" }, { level: "error" }, { level: "warning" }] }, null);
  assert.equal(next?.key, "checks");
  assert.equal(next?.detail, "2 hata onayı engelliyor");
  assert.equal(next?.action?.href, "#checks");
  assert.equal(steps.find((s) => s.key === "approve")?.state, "blocked");
});

test("warnings only: render is the next step, with or without audio", () => {
  const noAudio = computePlanSteps({ ...base, issues: [{ level: "warning" }] }, { status: null });
  assert.equal(noAudio.steps[1].detail, "Hata yok · 1 uyarı");
  assert.equal(noAudio.next?.key, "render");
  assert.equal(noAudio.steps.find((x) => x.key === "approve")?.state, "upcoming");
  const withAudio = computePlanSteps({ ...base, issues: [{ level: "warning" }] }, { status: "ready" });
  assert.equal(withAudio.next?.key, "render");
  assert.equal(withAudio.next?.action?.href, "#render");
});

test("approved → render; rendered → review of this plan's own latest video", () => {
  const approved = computePlanSteps({ ...base, status: "approved" }, { status: "ready" });
  assert.equal(approved.next?.key, "render");
  const rendered = computePlanSteps(
    {
      ...base,
      status: "approved",
      render: { status: "done" },
      creatives: [
        { creative_id: 318, type: "video", approval_status: "rejected" },
        { creative_id: 320, type: "video", approval_status: "pending" },
        { creative_id: 321, type: "visual", approval_status: "pending" },
      ],
    },
    { status: "ready" },
  );
  assert.equal(rendered.next?.key, "review");
  assert.equal(rendered.next?.action?.href, "/creatives/320");
});
