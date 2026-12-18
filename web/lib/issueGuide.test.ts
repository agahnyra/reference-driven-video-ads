import { test } from "node:test";
import assert from "node:assert/strict";
import { GUIDED_RULES, guideIssue } from "./issueGuide.ts";

// Messages below are the f-strings of backend/app/p4_planning/rules.py filled as in stored plan issues.

test("n13_category_by: category and seconds come from the message, one text action per early slot", () => {
  const g = guideIssue({
    rule: "n13_category_by",
    message:
      "the category 'deckbuilder' (brief.category) must be in a headline that starts by 3 s (no headline names it, on the take; " +
      "render N-13 category_by): put it in the headline of a slot that starts by 3 s",
    slots: [1, 0],
  });
  assert.ok(g);
  assert.equal(g.title, "İlk 3 saniyede başlayan bir başlıkta kategori ('deckbuilder') geçmeli.");
  assert.equal(g.detail, "Şu an: hiçbir başlıkta geçmiyor.");
  assert.deepEqual(
    g.actions.map((a) => [a.slot, a.field]),
    [
      [0, "text"],
      [1, "text"],
    ],
  );
  assert.equal(g.actions[1].label, "Slot 2: ekran metnine kategoriyi ekle");
});

test("n13_brand_by: brand is read from the message (no project name in code), adds the voiceover action", () => {
  const g = guideIssue({
    rule: "n13_brand_by",
    message:
      "the brand 'Nordwick' must be spoken or in a headline by 5 s (spoken at 6.20 s, on the take; render N-13 brand_by): " +
      "say it in a sentence that starts by then, or put it in an early headline",
    slots: [0, 1, 2],
  });
  assert.ok(g);
  assert.equal(g.title, "Marka ('Nordwick') ilk 5 saniyede başlıkta ya da seslendirmede geçmeli.");
  assert.equal(g.detail, "Şu an: seslendirmede 6,2 sn'de geçiyor.");
  assert.equal(g.actions.at(-1)?.field, "audio");
  assert.equal(g.actions.filter((a) => a.field === "text").length, 3);
});

test("text_reading_time and rule_3 templates", () => {
  const t = guideIssue({
    rule: "text_reading_time",
    message:
      "slot 3: on-screen text 'Kutudan al' has 10 characters and needs 0.83 s to read (15 characters per second, at least 0.834 s) " +
      "but is fully readable 0.83 s (shown 0.90 s less 0.07 s of entry animation)",
    slots: [2],
  });
  assert.equal(t?.title, "Ekran metni ('Kutudan al') okunacak kadar uzun kalmıyor: 10 karakter için 0,83 sn gerekli.");
  assert.deepEqual(t?.actions, [{ label: "Slot 3: metni kısalt", slot: 2, field: "text" }]);
  const r = guideIssue({ rule: "rule_3", message: "slots 1 and 2 share scale, camera movement and product part", slots: [0, 1] });
  assert.deepEqual(r?.actions, [{ label: "Slot 2: klibi değiştir", slot: 1, field: "clip" }]);
});

test("concept_beat_text, edit_coverage, hook_in_use, claim_check", () => {
  assert.equal(
    guideIssue({ rule: "concept_beat_text", message: "sequence 3 (transformation): no headline carries this beat on one of slots [4, 5]", slots: [3, 4] })?.title,
    "Konseptin 3. bölümünü ('transformation') taşıyan bir başlık yok; bu bölümün slotlarından birine başlık koyun.",
  );
  assert.equal(
    guideIssue({
      rule: "edit_coverage",
      message: "only 55% of the slots carry a treatment, a headline or a non-cut transition (at least 60%); slots [2, 4] have none",
      slots: [1, 3],
    })?.title,
    "Efekt, başlık ya da kesme dışı geçiş taşıyan slot oranı %55; en az %60 olmalı.",
  );
  const h = guideIssue({
    rule: "hook_in_use",
    message: "the first 2 s show the product in use for 0.00 s (at least 1 s: a clip tagged product_in_use)",
    slots: [],
  });
  assert.equal(h?.title, "İlk 2 saniyede ürün kullanımda 0 sn görünüyor; en az 1 sn olmalı.");
  assert.deepEqual(h?.actions.map((a) => a.slot), [0]);
  assert.equal(
    guideIssue({ rule: "claim_check", message: "slot 7 headline: 'Eğilmezsin' claims more than the verified facts state", slots: [6] })?.title,
    "Başlık ('Eğilmezsin') doğrulanmış bilgilerin söylemediği bir iddia içeriyor.",
  );
});

test("unknown rule returns null; a malformed message still gives a Turkish title", () => {
  assert.equal(guideIssue({ rule: "brand_new_rule", message: "x", slots: [] }), null);
  const g = guideIssue({ rule: "n13_category_by", message: "", slots: [] });
  assert.ok(g && g.title.includes("kategori"));
  assert.deepEqual(g?.actions, []);
});

test("every error-level rule named in the task has a template", () => {
  for (const r of ["n13_category_by", "n13_brand_by", "text_reading_time", "rule_3", "hook_in_use", "concept_beat_text", "edit_coverage", "claim_check"]) {
    assert.ok(GUIDED_RULES.includes(r), r);
  }
});
