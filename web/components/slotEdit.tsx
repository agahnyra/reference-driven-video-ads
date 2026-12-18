"use client";

// Slot edit decisions in the storyboard (contract: planning_routes.py GET /plans/{id}/edit-options and
// PATCH /slots/{id} {edit}). Options are code-filtered catalog tools (edit_tools.json) for the slot's role and the
// brief's goal; the server validates exactly as for the model and records FEEDBACK edit_treatment + change log (R6).
// The user picks tools and parameters only; times and screen positions are always computed by code.

import { useEffect, useState } from "react";
import { Badge, Button, Input, Select, cx } from "@/components/ui";
import type { EditOptions, EditParamSpec, EditPick, EditTool, SlotEdit, SlotEditInput } from "@/lib/planApi";

/** Turkish names for catalog tool ids (fallback: the catalog label). */
export const TOOL_LABEL: Record<string, string> = {
  punch_in: "Yakınlaştırma vuruşu",
  ken_burns: "Ken Burns hareketi",
  speed: "Hızlandırma",
  slow_mo: "Ağır çekim vuruşu",
  freeze: "Kare dondurma",
  callout: "Açıklama etiketi",
  impact: "Darbe efekti",
  headline: "Başlık stili",
  framing: "Kadraj",
  cut: "Düz kesme",
  dissolve: "Erime",
  whip: "Hızlı kaydırma (whip)",
  zoom: "Zoom geçişi",
  flash: "Flaş",
  glitch: "Glitch kesme",
  slide: "Kaydırma",
  dip_black: "Siyaha geçiş",
  look: "Renk görünümü",
  vignette: "Vinyet",
  sharpen: "Keskinleştirme",
  progress_bar: "İlerleme çubuğu",
  backdrop: "Arka plan",
  beat_pulse: "Vuruş nabzı",
};
const PARAM_LABEL: Record<string, string> = {
  at: "an",
  zoom: "yakınlık",
  factor: "kat",
  sec: "süre (sn)",
  direction: "yön",
  text: "metin",
  intensity: "yoğunluk",
  style: "stil",
};
const MOMENT_LABEL: Record<string, string> = { start: "başlangıç", evidence: "gözlenen an", middle: "orta", end: "son", beat: "vuruş" };
const SOURCE_LABEL: Record<string, { label: string; tone: "accent" | "warning" | "neutral" }> = {
  model: { label: "Model seçimi", tone: "accent" },
  user: { label: "Kullanıcı seçimi", tone: "warning" },
  profile: { label: "Profil tarifi", tone: "neutral" },
  code_default: { label: "Kod varsayılanı", tone: "neutral" },
};

export function toolLabel(id: string, tools?: Record<string, EditTool>): string {
  return TOOL_LABEL[id] ?? tools?.[id]?.label ?? id;
}

function defaults(tool: EditTool | undefined): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, spec] of Object.entries(tool?.params ?? {})) if (spec.default !== undefined) out[k] = spec.default;
  return out;
}

function fmtParam(k: string, v: unknown): string {
  const val = k === "at" && typeof v === "string" ? MOMENT_LABEL[v] ?? v : typeof v === "boolean" ? (v ? "evet" : "hayır") : String(v);
  return `${PARAM_LABEL[k] ?? k}: ${val}`;
}

function PickSummary({ pick, tools }: { pick: EditPick; tools?: Record<string, EditTool> }) {
  const params = Object.entries(pick.params ?? {});
  return (
    <span className="inline-flex flex-wrap items-center gap-1 rounded-md bg-white px-2 py-1 text-xs ring-1 ring-slate-200" title={tools?.[pick.tool]?.hint ?? undefined}>
      <span className="font-medium text-slate-800">{toolLabel(pick.tool, tools)}</span>
      {params.length > 0 && <span className="text-slate-500">({params.map(([k, v]) => fmtParam(k, v)).join(", ")})</span>}
    </span>
  );
}

export function SlotEditSection({
  edit,
  clipId,
  slotOptions,
  options,
  editable,
  isLast,
  onSave,
}: {
  edit: SlotEdit | null | undefined;
  /** The slot's current clip; an edit rationale written for another clip is stale (edit_rationale_stale). */
  clipId: number | null;
  slotOptions: EditOptions["slots"][number] | undefined;
  options: EditOptions | null;
  editable: boolean;
  isLast: boolean;
  onSave: (edit: SlotEditInput | null, ok: string) => Promise<void>;
}) {
  const tools = options?.tools;
  const [editing, setEditing] = useState(false);
  const [treatments, setTreatments] = useState<EditPick[]>(edit?.treatments ?? []);
  const [transition, setTransition] = useState<EditPick | null>(edit?.transition_out ?? null);
  const [rationale, setRationale] = useState(edit?.rationale ?? "");
  const [busy, setBusy] = useState<"save" | "reset" | null>(null);

  useEffect(() => {
    setTreatments(edit?.treatments ?? []);
    setTransition(edit?.transition_out ?? null);
    setRationale(edit?.rationale ?? "");
  }, [edit]);

  const stale = !!edit?.rationale && edit.for_clip != null && clipId != null && edit.for_clip !== clipId;

  const max = options?.max_treatments_per_slot ?? 0;
  // The headline style does not count towards max_treatments_per_slot (planning contract).
  const counted = treatments.filter((t) => t.tool !== "headline").length;
  const allowed = slotOptions?.treatments ?? [];
  const allowedTransitions = slotOptions?.transitions ?? [];
  const source = edit?.source ? SOURCE_LABEL[edit.source] ?? { label: edit.source, tone: "neutral" as const } : null;
  const noCatalog = !options || !options.catalog_version;

  async function run(kind: "save" | "reset") {
    setBusy(kind);
    try {
      if (kind === "save")
        await onSave(
          { treatments, transition_out: transition, ...(rationale.trim() ? { rationale: rationale.trim() } : {}) },
          "Düzenleme kararları kaydedildi",
        );
      else await onSave(null, "Profil tarifine dönüldü");
      setEditing(false);
    } catch {
      // the caller already showed the server's validation message as a toast; stay in edit mode
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="rounded-lg bg-slate-50 px-3 py-2.5 ring-1 ring-slate-200/60">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-500">Kurgu efektleri</span>
        {source && <Badge tone={source.tone}>{source.label}</Badge>}
        {!edit && <Badge>Profil tarifi{options?.profile ? `: ${options.profile}` : ""}</Badge>}
        {editable && !noCatalog && !editing && (
          <Button size="xs" variant="ghost" icon="edit" className="ml-auto" onClick={() => setEditing(true)}>
            Düzenle
          </Button>
        )}
      </div>

      {!editing ? (
        <div className="mt-1.5 space-y-1.5">
          {edit && (edit.treatments.length > 0 || edit.transition_out) ? (
            <div className="flex flex-wrap gap-1.5">
              {edit.treatments.map((t, i) => (
                <PickSummary key={i} pick={t} tools={tools} />
              ))}
              {edit.transition_out && (
                <span className="inline-flex items-center gap-1 text-xs text-slate-500">
                  sonraki slota geçiş → <PickSummary pick={edit.transition_out} tools={tools} />
                </span>
              )}
            </div>
          ) : (
            <p className="text-xs text-slate-500">
              {edit ? "Bu slotta efekt seçilmedi." : "Hedef profilinin kod tarifi uygulanır (render zamanında)."}
            </p>
          )}
          {(edit?.rationale || edit?.edit_note) && (
            <p className="text-xs text-slate-600">
              Gerekçe: {edit.rationale ?? edit.edit_note}
              {stale && (
                <span className="ml-1.5 inline-block" title="Model bu gerekçeyi başka bir klip için yazdı; düzenleyip yeniden kaydedin.">
                  <Badge tone="warning">Klip #{edit.for_clip} için yazıldı</Badge>
                </span>
              )}
            </p>
          )}
        </div>
      ) : (
        <div className="mt-2 space-y-3">
          <p className="text-[11px] text-slate-500">
            Yalnızca bu rol ve hedef için katalogda izin verilen araçlar listelenir (edit_tools.json {options?.catalog_version}). Zamanlamayı ve
            konumu kod hesaplar; kayıt sunucuda modelle aynı kurallarla doğrulanır.
          </p>
          {treatments.map((t, i) => (
            <PickEditor
              key={i}
              pick={t}
              choices={allowed}
              tools={tools}
              onChange={(p) => setTreatments((ts) => ts.map((x, j) => (j === i ? p : x)))}
              onRemove={() => setTreatments((ts) => ts.filter((_, j) => j !== i))}
            />
          ))}
          {allowed.length > 0 && (counted < max || (allowed.includes("headline") && !treatments.some((t) => t.tool === "headline"))) && (
            <Button
              size="xs"
              variant="secondary"
              icon="plus"
              onClick={() => setTreatments((ts) => [...ts, { tool: allowed[0], params: defaults(tools?.[allowed[0]]) }])}
            >
              Efekt ekle ({counted}/{max})
            </Button>
          )}
          {!isLast && allowedTransitions.length > 0 && (
            <div>
              <div className="mb-1 text-xs font-medium text-slate-600">Sonraki slota geçiş</div>
              {transition ? (
                <PickEditor pick={transition} choices={allowedTransitions} tools={tools} onChange={setTransition} onRemove={() => setTransition(null)} />
              ) : (
                <Button
                  size="xs"
                  variant="secondary"
                  icon="plus"
                  onClick={() => setTransition({ tool: allowedTransitions[0], params: defaults(tools?.[allowedTransitions[0]]) })}
                >
                  Geçiş seç (boş: kod varsayılanı)
                </Button>
              )}
            </div>
          )}
          <label className="block">
            <span className="mb-1 block text-xs font-medium text-slate-600">Kurgu gerekçesi (isteğe bağlı)</span>
            <Input
              className="py-1.5 text-xs"
              maxLength={300}
              value={rationale}
              placeholder="Bu efektler neden bu slota uygun?"
              onChange={(e) => setRationale(e.target.value)}
            />
            {stale && <span className="mt-1 block text-[11px] text-amber-700">Mevcut gerekçe klip #{edit?.for_clip} için yazılmış; güncelleyin.</span>}
          </label>
          <div className="flex flex-wrap gap-2 border-t border-slate-200 pt-2">
            <Button size="xs" icon="check" loading={busy === "save"} disabled={busy !== null} onClick={() => void run("save")}>
              Kaydet
            </Button>
            {edit && (
              <Button size="xs" variant="ghost" loading={busy === "reset"} disabled={busy !== null} onClick={() => void run("reset")}>
                Profil tarifine dön
              </Button>
            )}
            <Button
              size="xs"
              variant="ghost"
              disabled={busy !== null}
              onClick={() => {
                setTreatments(edit?.treatments ?? []);
                setTransition(edit?.transition_out ?? null);
                setRationale(edit?.rationale ?? "");
                setEditing(false);
              }}
            >
              Vazgeç
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}

function PickEditor({
  pick,
  choices,
  tools,
  onChange,
  onRemove,
}: {
  pick: EditPick;
  choices: string[];
  tools?: Record<string, EditTool>;
  onChange: (p: EditPick) => void;
  onRemove: () => void;
}) {
  const tool = tools?.[pick.tool];
  const list = choices.includes(pick.tool) ? choices : [pick.tool, ...choices];
  return (
    <div className="flex flex-wrap items-center gap-2 rounded-md bg-white p-2 ring-1 ring-slate-200">
      <Select
        className="w-48 py-1.5 text-xs"
        value={pick.tool}
        onChange={(e) => onChange({ tool: e.target.value, params: defaults(tools?.[e.target.value]) })}
        title={tool?.hint ?? undefined}
      >
        {list.map((id) => (
          <option key={id} value={id}>
            {toolLabel(id, tools)}
          </option>
        ))}
      </Select>
      {Object.entries(tool?.params ?? {}).map(([k, spec]) => (
        <ParamInput key={k} name={k} spec={spec} value={pick.params[k]} onChange={(v) => onChange({ ...pick, params: { ...pick.params, [k]: v } })} />
      ))}
      <Button size="xs" variant="ghost" icon="x" className="ml-auto" onClick={onRemove} title="Kaldır">
        <span className="sr-only">Kaldır</span>
      </Button>
    </div>
  );
}

function ParamInput({ name, spec, value, onChange }: { name: string; spec: EditParamSpec; value: unknown; onChange: (v: unknown) => void }) {
  const lbl = PARAM_LABEL[name] ?? name;
  if (spec.type === "enum") {
    return (
      <label className="flex items-center gap-1 text-xs text-slate-600">
        {lbl}
        <Select className="w-32 py-1 text-xs" value={String(value ?? spec.default ?? "")} onChange={(e) => onChange(e.target.value)}>
          {spec.values.map((v) => (
            <option key={String(v)} value={String(v)}>
              {name === "at" ? MOMENT_LABEL[String(v)] ?? String(v) : String(v)}
            </option>
          ))}
        </Select>
      </label>
    );
  }
  if (spec.type === "bool") {
    return (
      <label className="flex items-center gap-1 text-xs text-slate-600">
        <input type="checkbox" className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600" checked={Boolean(value ?? spec.default)} onChange={(e) => onChange(e.target.checked)} />
        {lbl}
      </label>
    );
  }
  if (spec.type === "number") {
    const n = Number(value ?? spec.default);
    const bad = (spec.min !== undefined && n < spec.min) || (spec.max !== undefined && n > spec.max);
    return (
      <label className="flex items-center gap-1 text-xs text-slate-600" title={`${spec.min ?? "–"} … ${spec.max ?? "–"}`}>
        {lbl}
        <Input
          type="number"
          step="any"
          min={spec.min}
          max={spec.max}
          className={cx("w-20 py-1 text-xs", bad && "ring-rose-400")}
          value={String(value ?? spec.default ?? "")}
          onChange={(e) => onChange(e.target.value === "" ? undefined : Number(e.target.value))}
        />
      </label>
    );
  }
  return (
    <label className="flex items-center gap-1 text-xs text-slate-600">
      {lbl}
      <Input className="w-36 py-1 text-xs" maxLength={spec.max_chars} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} />
    </label>
  );
}
