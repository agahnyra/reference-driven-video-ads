"use client";

// Plan concept (concept stage, config/instructions/plan_concept.md): the model picks pacing, edit profile,
// one message and a hook approach among code-made options; on failure the goal defaults are used (fallback).
// Whole-video edit choices (look, flags) and treatments dropped by code validation are shown here as well
// (R8 traceability).

import { Badge, Card, Disclosure } from "@/components/ui";
import { toolLabel } from "@/components/slotEdit";
import { EDIT_PROFILE_LABEL, HOOK_TYPE_LABEL, LOOK_LABEL, PACING_LABEL, humanizeKey } from "@/lib/labels";
import { readConcept } from "@/lib/conceptView";
import type { PlanDetail } from "@/lib/planApi";

function flagValue(k: string, v: unknown): string {
  if (typeof v === "boolean") return v ? "açık" : "kapalı";
  if (k === "look" && typeof v === "string") return LOOK_LABEL[v] ?? humanizeKey(v);
  return String(v);
}


function Item({ label, value, hint, sub }: { label: string; value: React.ReactNode; hint?: string; sub?: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-slate-500">{label}</dt>
      <dd className="mt-0.5 text-sm font-medium text-slate-900" title={hint}>
        {value ?? "–"}
        {sub && <span className="ml-1.5 text-xs font-normal text-slate-500">({sub})</span>}
      </dd>
    </div>
  );
}

export function ConceptCard({ plan: p }: { plan: PlanDetail }) {
  // Read defensively: a hand-written concept has no model fields (lib/conceptView.ts).
  const c = readConcept(p.concept);
  const video = p.edit?.video;
  const pacing = c?.pacing ?? p.pacing?.variant ?? null;
  const profile = video?.profile ?? c?.edit_profile ?? null;
  const req = p.requested ?? {};
  const SRC: Record<string, string> = { user: "kullanıcı seçti", model: "model seçti", goal_default: "hedef varsayılanı" };
  const pacingSrc = req.pacing
    ? "kullanıcı seçti"
    : c?.fallback
      ? "hedef varsayılanı"
      : c?.authored
        ? "elle yazıldı"
        : c
          ? "model seçti"
          : undefined;
  const profileSrc = req.edit_profile ? "kullanıcı seçti" : video?.profile_source ? SRC[String(video.profile_source)] ?? String(video.profile_source) : undefined;
  const flags = Object.entries(video ?? {}).filter(([k]) => !["profile", "profile_source", "source", "rationale"].includes(k));

  return (
    <Card
      title="Kurgu konsepti"
      icon="target"
      description="Model, koddan gelen seçenekler arasından seçer; geçersiz seçimler kodla düşürülür."
      actions={
        c &&
        (c.authored ? (
          <Badge tone="neutral" title={c.authored.source ?? undefined}>
            Elle yazılmış konsept
          </Badge>
        ) : c.fallback ? (
          <Badge tone="warning" title={c.errors.join("; ")}>
            Hedef varsayılanı (model yanıtı kullanılamadı)
          </Badge>
        ) : (
          <Badge tone="accent">Model seçimi</Badge>
        ))
      }
    >
      <dl className="grid gap-4 sm:grid-cols-3">
        <Item label="Tempo" value={pacing ? PACING_LABEL[pacing] ?? pacing : null} hint={pacing ?? undefined} sub={pacingSrc} />
        <Item label="Kurgu profili" value={profile ? EDIT_PROFILE_LABEL[profile] ?? profile : null} hint={profile ?? undefined} sub={profileSrc} />
        <Item
          label="Hook yaklaşımı"
          value={c?.hook_approach ? HOOK_TYPE_LABEL[c.hook_approach] ?? humanizeKey(c.hook_approach) : null}
          hint={c?.hook_approach ?? undefined}
        />
      </dl>
      {c?.authored?.title && (
        <div className="mt-4">
          <div className="text-xs text-slate-500">Konsept</div>
          <p className="mt-0.5 text-sm font-medium text-slate-800">{c.authored.title}</p>
          {c.authored.source && <p className="mt-0.5 text-[11px] text-slate-500">Kaynak: {c.authored.source}</p>}
        </div>
      )}
      {c?.arc && (
        <div className="mt-4">
          <div className="text-xs text-slate-500">Kurgu yayı</div>
          <p className="mt-0.5 text-sm text-slate-800">{c.arc}</p>
        </div>
      )}
      {c?.message && (
        <div className="mt-4 rounded-lg bg-indigo-50 px-3 py-2 text-sm text-indigo-900">
          <span className="text-xs font-medium text-indigo-700">Tek mesaj: </span>
          {c.message}
        </div>
      )}
      {(c?.rationale || video?.rationale) && (
        <p className="mt-3 text-sm text-slate-700">
          <span className="text-xs font-medium text-slate-500">Gerekçe: </span>
          {c?.rationale ?? video?.rationale}
        </p>
      )}
      {flags.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {flags.map(([k, v]) => (
            <Badge key={k} title={k}>
              {toolLabel(k)}: {flagValue(k, v)}
            </Badge>
          ))}
        </div>
      )}
      {(p.dropped_edits?.length ?? 0) > 0 && (
        <div className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800">
          Kural dışı olduğu için kodla düşürülen efektler: {p.dropped_edits!.join(" · ")}
        </div>
      )}
      {c && !c.authored && (
        <Disclosure title="Model izi">
          <div className="space-y-1 text-xs text-slate-600">
            <div>
              Model: <span className="font-mono">{c.model_version ?? "–"}</span> · düzeltme turu {c.rounds ?? "–"}
              {p.pacing?.template_source && <> · şablon kaynağı {p.pacing.template_source}</>}
              {p.edit?.catalog_version && <> · edit_tools {p.edit.catalog_version}</>}
            </div>
            {c.errors.length > 0 && <div className="text-amber-700">Doğrulama hataları: {c.errors.join("; ")}</div>}
          </div>
        </Disclosure>
      )}
    </Card>
  );
}
