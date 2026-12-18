"use client";

// Applied edit treatments from the render report:
// report.editing.edit = {profile, profile_source, video, slots, boundaries, dropped, beats, events, ...} and per slot
// report.slots[i].render.treatments = what was actually applied (resolved params, notes, dropped flag). Read-only (R8).

import { toolLabel } from "@/components/slotEdit";
import { Badge, Card, cx } from "@/components/ui";
import { EDIT_PROFILE_LABEL, LOOK_LABEL } from "@/lib/labels";
import type { AppliedTreatment, EditingBlock } from "@/lib/planApi";

const SOURCE_LABEL: Record<string, string> = {
  model: "model",
  user: "kullanıcı",
  override: "render seçeneği",
  "render override": "render seçeneği",
  brand_kit: "marka kiti",
  plan: "plan",
  goal: "hedef",
};

function srcLabel(src?: string): string {
  if (!src) return "–";
  if (src.startsWith("profile:")) {
    const id = src.slice("profile:".length);
    return `profil ${EDIT_PROFILE_LABEL[id] ?? id}`;
  }
  return SOURCE_LABEL[src] ?? src;
}

function Chip({ t }: { t: AppliedTreatment }) {
  const params = Object.entries(t.params ?? {}).filter(([k]) => k !== "name");
  const title = [
    `kaynak: ${srcLabel(t.source)}`,
    params.length ? `parametreler: ${params.map(([k, v]) => `${k}=${String(v)}`).join(", ")}` : "",
    ...(t.notes ?? []),
  ]
    .filter(Boolean)
    .join("\n");
  return (
    <span
      title={title}
      className={cx(
        "inline-flex items-center rounded-md px-1.5 py-0.5 text-[11px] ring-1 ring-inset",
        t.dropped ? "bg-slate-50 text-slate-400 line-through ring-slate-200" : "bg-indigo-50 text-indigo-800 ring-indigo-200",
      )}
    >
      {toolLabel(t.tool)}
      {t.tool === "look" && typeof t.params?.name === "string" ? `: ${LOOK_LABEL[t.params.name] ?? t.params.name}` : ""}
    </span>
  );
}

export function EditingSummary({
  edit,
  slotTreatments,
  slotLabels,
}: {
  edit: EditingBlock | null | undefined;
  slotTreatments: (AppliedTreatment[] | undefined)[];
  slotLabels: string[];
}) {
  if (!edit && slotTreatments.every((t) => !t || t.length === 0)) return null;
  const video = Object.values(edit?.video ?? {});
  return (
    <Card
      title="Uygulanan kurgu efektleri"
      icon="sparkles"
      description="Render'da gerçekten uygulananlar. Zamanlama ve konumu kod hesapladı; üstü çizili olanlar kural nedeniyle düşürüldü (ipucunda gerekçe)."
      actions={
        edit?.profile && (
          <Badge tone="accent" title={`kaynak: ${srcLabel(edit.profile_source)}`}>
            Profil: {EDIT_PROFILE_LABEL[edit.profile] ?? edit.profile} · {srcLabel(edit.profile_source)}
          </Badge>
        )
      }
    >
      {video.length > 0 && (
        <div className="mb-3 flex flex-wrap items-center gap-1.5">
          <span className="text-xs font-medium text-slate-500">Tüm video:</span>
          {video.map((t) => (
            <Chip key={t.tool} t={t} />
          ))}
          {edit?.beats?.count ? (
            <span className="text-xs text-slate-500">
              · {edit.beats.count} vuruş ({edit.beats.source ?? "–"})
            </span>
          ) : null}
        </div>
      )}
      <ul className="divide-y divide-slate-100 text-sm">
        {slotLabels.map((label, i) => {
          const applied = slotTreatments[i] ?? edit?.slots?.[i] ?? [];
          const boundary = edit?.boundaries?.[i];
          if (applied.length === 0 && !boundary) return null;
          return (
            <li key={i} className="flex flex-wrap items-center gap-1.5 py-1.5">
              <span className="w-28 shrink-0 text-xs font-medium text-slate-700">{label}</span>
              {applied.map((t, k) => (
                <Chip key={k} t={t} />
              ))}
              {boundary && (
                <span className="inline-flex items-center gap-1 text-xs text-slate-500">
                  geçiş → <Chip t={boundary} />
                </span>
              )}
            </li>
          );
        })}
      </ul>
      {(edit?.dropped?.length ?? 0) > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs text-slate-500">
          <span className="font-medium">Düşürülenler:</span>
          {edit!.dropped!.map((d, i) => (
            <span key={i} title={d.reason} className="rounded-md bg-slate-50 px-1.5 py-0.5 text-slate-400 line-through ring-1 ring-slate-200">
              {toolLabel(d.tool)}
              {d.slot !== undefined ? ` (slot ${d.slot + 1})` : ""}
            </span>
          ))}
        </div>
      )}
    </Card>
  );
}
