"use client";

// Exclusion spans of a media (R9, KVKK, report §3.7). Footage that must never appear in an output — e.g. third-party
// content on a phone screen — is excluded with a reason; the backend re-gates the clips at once and planning refuses
// slots that overlap it. Spans found by the screen-content check (source "model") are shown read-only; the user's
// spans are saved as a whole list (PUT /media/{id}/exclusions).

import { useEffect, useState, type FormEvent } from "react";
import { fmtClock, reasonLabel } from "@/components/mediaQuality";
import { useToast } from "@/components/toast";
import { Badge, Button, Callout, Dialog, Field, Input, Select } from "@/components/ui";
import { api, errorMessage, mediaApi, type Media, type MediaExclusion, type MediaExclusionIn } from "@/lib/api";

/** Fallback until config/settings/screen_content.json exclusion_reasons is readable. */
const DEFAULT_REASONS = ["third_party_content", "personal_data", "recording_artifact", "other"];

/** "1:15.4", "75.4", "75" -> seconds; null when unreadable. */
export function parseClock(v: string): number | null {
  const t = v.trim().replace(",", ".");
  if (!t) return null;
  const parts = t.split(":").map(Number);
  if (parts.some((n) => Number.isNaN(n) || n < 0)) return null;
  return parts.reduce((acc, n) => acc * 60 + n, 0);
}

function useExclusionReasons(): string[] {
  const [reasons, setReasons] = useState<string[]>(DEFAULT_REASONS);
  useEffect(() => {
    let cancelled = false;
    api
      .getSettings("screen_content")
      .then((doc) => {
        const v = doc.items?.exclusion_reasons?.value;
        if (!cancelled && Array.isArray(v) && v.length) setReasons(v.map(String));
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);
  return reasons;
}

const isModel = (x: MediaExclusion) => x.source === "model";
const toIn = (x: MediaExclusion): MediaExclusionIn => ({ start: x.start, end: x.end, reason: x.reason, note: x.note ?? null });

export function ExclusionPanel({
  mediaId,
  duration,
  items,
  supported,
  canEdit,
  now,
  playedRange,
  onPlay,
  onSaved,
}: {
  mediaId: number;
  duration: number;
  items: MediaExclusion[];
  /** false while the backend has no exclusion support (MediaOut.exclusions absent) */
  supported: boolean;
  canEdit: boolean;
  now: () => number | null;
  playedRange: { start: number; end: number } | null;
  onPlay: (r: { start: number; end: number }) => void;
  onSaved: (m: Media) => void;
}) {
  const toast = useToast();
  const reasons = useExclusionReasons();
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [reason, setReason] = useState<string>("third_party_content");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [confirm, setConfirm] = useState<MediaExclusion | null>(null);

  const userItems = items.filter((x) => !isModel(x));
  const sorted = [...items].sort((a, b) => a.start - b.start);

  const s = parseClock(start);
  const e = parseClock(end);
  const invalid =
    s === null || e === null
      ? null
      : s >= e
        ? "Bitiş başlangıçtan sonra olmalı."
        : duration && s >= duration
          ? `Başlangıç videonun süresini (${fmtClock(duration)}) aşıyor.`
          : null;

  const setFromNow = (which: "start" | "end") => {
    const t = now();
    if (t === null) return;
    (which === "start" ? setStart : setEnd)(t.toFixed(1));
  };

  async function save(next: MediaExclusionIn[], ok: () => void) {
    setBusy(true);
    try {
      onSaved(await mediaApi.setExclusions(mediaId, next));
      ok();
    } catch (err) {
      toast.error("Kaydedilemedi", errorMessage(err));
    } finally {
      setBusy(false);
      setConfirm(null);
    }
  }

  function submit(ev: FormEvent) {
    ev.preventDefault();
    if (s === null || e === null || invalid) return;
    void save([...userItems.map(toIn), { start: s, end: e, reason, note: note.trim() || null }], () => {
      toast.success(
        "Aralık dışlandı",
        `${fmtClock(s)}–${fmtClock(e)} kütüphaneden hemen çıkarıldı; planlama bu aralıktan klip seçmez.`,
      );
      setStart("");
      setEnd("");
      setNote("");
    });
  }

  function remove(x: MediaExclusion) {
    void save(
      userItems.filter((y) => y !== x).map(toIn),
      () => toast.info("Dışlama kaldırıldı", `${fmtClock(x.start)}–${fmtClock(x.end)} yeniden kullanılabilir.`),
    );
  }

  if (!supported) {
    return (
      <Callout tone="neutral">
        Elle dışlama analiz servisinde henüz açık değil. Açıldığında buradan bir aralığı nedeniyle birlikte
        dışlayabilirsiniz.
      </Callout>
    );
  }

  return (
    <div className="space-y-4">
      {sorted.length === 0 ? (
        <p className="text-sm text-slate-500">Dışlanan aralık yok.</p>
      ) : (
        <ul className="divide-y divide-slate-100 rounded-lg ring-1 ring-slate-200">
          {sorted.map((x, i) => (
            <li key={`${x.source}-${x.start}-${i}`} className="flex items-start gap-3 px-3 py-2 text-sm">
              <button
                type="button"
                className="shrink-0 tabular-nums text-violet-700 hover:underline"
                onClick={() => onPlay({ start: x.start, end: x.end })}
                title="Bu aralığı oynat"
              >
                {fmtClock(x.start)}–{fmtClock(x.end)}
              </button>
              <div className="min-w-0 flex-1">
                <Badge tone="accent">{reasonLabel(x.reason)}</Badge>
                <span className="ml-2 text-[11px] text-slate-500">
                  {isModel(x) ? "ekran içeriği kontrolü" : "elle"}
                  {x.at ? ` · ${new Date(x.at * 1000).toLocaleDateString("tr-TR")}` : ""}
                </span>
                {x.note && <div className="mt-0.5 text-xs text-slate-600">{x.note}</div>}
              </div>
              {canEdit && !isModel(x) && (
                <Button
                  size="xs"
                  variant="ghost"
                  icon="trash"
                  aria-label="Dışlamayı kaldır"
                  className="text-rose-600 hover:bg-rose-50"
                  disabled={busy}
                  onClick={() => setConfirm(x)}
                />
              )}
            </li>
          ))}
        </ul>
      )}

      {canEdit && (
        <form onSubmit={submit} className="space-y-3 rounded-lg bg-slate-50 p-4 ring-1 ring-inset ring-slate-200">
          <div className="text-sm font-medium text-slate-900">Aralığı dışla</div>
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label="Başlangıç (sn ya da d:ss)" required>
              <div className="flex gap-2">
                <Input value={start} onChange={(ev) => setStart(ev.target.value)} placeholder="408" inputMode="decimal" />
                <Button type="button" size="xs" variant="secondary" onClick={() => setFromNow("start")} title="Oynatıcının şu anki konumu">
                  Şu an
                </Button>
              </div>
            </Field>
            <Field label="Bitiş (sn ya da d:ss)" required>
              <div className="flex gap-2">
                <Input value={end} onChange={(ev) => setEnd(ev.target.value)} placeholder="7:21" inputMode="decimal" />
                <Button type="button" size="xs" variant="secondary" onClick={() => setFromNow("end")} title="Oynatıcının şu anki konumu">
                  Şu an
                </Button>
              </div>
            </Field>
          </div>
          {playedRange && (
            <button
              type="button"
              className="text-xs text-indigo-700 hover:underline"
              onClick={() => {
                setStart(playedRange.start.toFixed(1));
                setEnd(playedRange.end.toFixed(1));
              }}
            >
              Oynatılan aralığı kullan ({fmtClock(playedRange.start)}–{fmtClock(playedRange.end)})
            </button>
          )}
          <div className="grid gap-3 sm:grid-cols-[220px_1fr]">
            <Field label="Neden" required>
              <Select value={reason} onChange={(ev) => setReason(ev.target.value)}>
                {reasons.map((r) => (
                  <option key={r} value={r}>
                    {reasonLabel(r)}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Not" hint="Ne görüldüğünü kısaca yazın. Kullanıcı adı, isim ya da başka kişisel veri yazmayın (KVKK).">
              <Input
                value={note}
                onChange={(ev) => setNote(ev.target.value)}
                maxLength={300}
                placeholder="Telefon ekranında başka bir uygulamanın içeriği"
              />
            </Field>
          </div>
          {invalid && <p className="text-xs text-rose-700">{invalid}</p>}
          <Button type="submit" icon="shield" loading={busy} disabled={s === null || e === null || !!invalid}>
            Dışla
          </Button>
        </form>
      )}

      <Dialog
        open={confirm !== null}
        onClose={() => setConfirm(null)}
        title="Dışlamayı kaldır"
        description={confirm ? `${fmtClock(confirm.start)}–${fmtClock(confirm.end)} · ${reasonLabel(confirm.reason)}` : undefined}
        footer={
          <>
            <Button variant="secondary" onClick={() => setConfirm(null)}>
              Vazgeç
            </Button>
            <Button variant="danger" icon="trash" loading={busy} onClick={() => confirm && remove(confirm)}>
              Kaldır
            </Button>
          </>
        }
      >
        <p className="text-sm text-slate-700">Bu aralık yeniden klip ve plan seçimine açılır.</p>
      </Dialog>
    </div>
  );
}
