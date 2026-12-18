import { test } from "node:test";
import assert from "node:assert/strict";
import { EXCLUSION_REASON_LABEL, exclusionReasonLabel } from "./labels.ts";

test("every screen_content 1.2 exclusion reason has a Turkish label", () => {
  for (const r of ["third_party_content", "personal_data", "recording_artifact", "other"]) {
    assert.ok(EXCLUSION_REASON_LABEL[r], r);
  }
  assert.equal(EXCLUSION_REASON_LABEL.recording_artifact, "Kayıt artefaktı");
});

test("span exclusion reason keeps the note behind the Turkish label (clip 568 shape)", () => {
  const raw =
    "recording_artifact: a debug or console window is visible over the left side of the game (screen-content check, screen_content@1.2)";
  assert.equal(
    exclusionReasonLabel(raw),
    "Kayıt artefaktı: a debug or console window is visible over the left side of the game (screen-content check, screen_content@1.2)",
  );
  assert.equal(exclusionReasonLabel("third_party_content: a logo"), "Üçüncü kişi içeriği: a logo");
});

test("other reason shapes are unchanged", () => {
  assert.equal(exclusionReasonLabel(null), "");
  assert.equal(exclusionReasonLabel("superseded by re-analysis"), "yeniden analizle yenilendi");
  assert.equal(exclusionReasonLabel("unknown_reason: x"), "unknown reason: x");
});
