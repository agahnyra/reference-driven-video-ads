"use client";

import { useParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { ContextBox, OptionGroup, WindowedVideo } from "@/components/evaluation";
import { useToast } from "@/components/toast";
import {
  Badge,
  Callout,
  Card,
  Checkbox,
  EmptyState,
  ErrorBox,
  Input,
  Loading,
  PageHeader,
  ProgressBar,
} from "@/components/ui";
import { evalApi, errorMessage, type ConsensusView } from "@/lib/evalApi";
import { useLoad } from "@/lib/useLoad";

const ITEM_TYPE_LABEL: Record<string, string> = { clip: "Klip", reference: "Referans" };

/**
 * RQ1 consensus screen (T3.7, §3.6.2): only the questions on which the two coders disagree, with both answers.
 * The model's answers are never shown here, so the consensus label stays independent of the model.
 */
export default function ConsensusPage() {
  const { id } = useParams<{ id: string }>();
  const sampleId = Number(id);
  const toast = useToast();
  const view = useLoad<ConsensusView>(() => evalApi.consensus(sampleId), [sampleId]);
  const [token, setToken] = useState<string | null>(null);
  const [tokenError, setTokenError] = useState<string | null>(null);
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [onlyOpen, setOnlyOpen] = useState(true);

  const loadToken = useCallback(() => {
    setTokenError(null);
    evalApi
      .mediaToken(sampleId)
      .then((r) => setToken(r.token))
      .catch((err) => setTokenError(errorMessage(err)));
  }, [sampleId]);

  useEffect(() => {
    loadToken();
  }, [loadToken]);

  async function choose(uid: string, indicator: string, unit: number, answer: string) {
    try {
      await evalApi.setConsensus(sampleId, { uid, indicator, unit, answer, note: notes[`${uid}:${indicator}:${unit}`] });
      view.setData(
        view.data && {
          ...view.data,
          items: view.data.items.map((it) =>
            it.uid !== uid
              ? it
              : {
                  ...it,
                  disagreements: it.disagreements.map((d) =>
                    d.indicator === indicator && d.unit === unit ? { ...d, consensus: answer } : d,
                  ),
                },
          ),
          summary: {
            ...view.data.summary,
            resolved:
              view.data.summary.resolved +
              (view.data.items.find((i) => i.uid === uid)?.disagreements.find((d) => d.indicator === indicator && d.unit === unit)
                ?.consensus
                ? 0
                : 1),
          },
        },
      );
      toast.success("Uzlaşı kaydedildi", `${indicator}: ${answer.replace(/_/g, " ")}`);
    } catch (err) {
      toast.error("Uzlaşı kaydedilemedi", errorMessage(err));
    }
  }

  const v = view.data;
  const items = (v?.items ?? []).filter((it) => !onlyOpen || it.disagreements.some((d) => !d.consensus));
  const total = v?.summary.disagreements ?? 0;
  const resolved = v?.summary.resolved ?? 0;

  return (
    <div className="space-y-6">
      <PageHeader
        breadcrumbs={[
          { label: "Değerlendirme", href: "/evaluation" },
          { label: `Örneklem #${sampleId}`, href: `/evaluation/${sampleId}` },
          { label: "Uzlaşı" },
        ]}
        title="Uzlaşı"
        subtitle={
          v
            ? `Kodlayıcılar ${v.coders.join(" ve ")} · iki kodlayıcının da kodladığı ${v.summary.items_coded_by_both} öğe`
            : "RQ1 uzlaşı etiketleri"
        }
        meta={<Badge tone="accent">RQ1</Badge>}
      />

      <Callout tone="info">
        <span title="§3.6.2">
          İki kodlayıcı bir araya gelir, öğeyi yeniden izler ve her anlaşmazlık için tek bir etikette uzlaşır; araştırmacı
          bunu burada kaydeder. Aynı cevaplar tanım gereği uzlaşıdır. Model cevapları gösterilmez.
        </span>
      </Callout>

      {v && total > 0 && (
        <div className="rounded-xl bg-white px-5 py-4 shadow-sm ring-1 ring-slate-200">
          <div className="mb-2 flex items-baseline justify-between gap-3 text-sm">
            <span className="font-medium text-slate-900">Çözülen anlaşmazlıklar</span>
            <span className="tabular-nums text-slate-600">
              {resolved}/{total}
            </span>
          </div>
          <ProgressBar value={total ? resolved / total : 0} tone={resolved >= total ? "success" : "accent"} />
        </div>
      )}

      <Checkbox
        checked={onlyOpen}
        onChange={setOnlyOpen}
        label="Yalnızca çözülmemiş anlaşmazlığı olan öğeleri göster"
      />

      <ErrorBox message={view.error} onRetry={() => void view.reload()} />
      <ErrorBox message={tokenError && `Videolar yüklenemedi: ${tokenError}`} onRetry={loadToken} />

      {view.loading && !v ? (
        <Loading />
      ) : !v ? null : items.length === 0 ? (
        <Card>
          <EmptyState
            icon="check"
            title={v.summary.disagreements > 0 ? "Tüm anlaşmazlıklar çözüldü" : "Henüz anlaşmazlık yok"}
            description={
              v.summary.disagreements > 0
                ? "Kaydedilen etiketleri görmek için filtreyi kaldırın."
                : "İki kodlayıcı aynı öğeleri kodladıkça farklı cevaplar burada görünür."
            }
          />
        </Card>
      ) : (
        items.map((it) => {
          const open = it.disagreements.filter((d) => !d.consensus).length;
          return (
            <Card
              key={it.uid}
              title={
                <span className="flex flex-wrap items-center gap-2">
                  <Badge tone={it.item_type === "clip" ? "accent" : "info"}>
                    {ITEM_TYPE_LABEL[it.item_type] ?? it.item_type}
                  </Badge>
                  {it.category}
                </span>
              }
              description={<span className="font-mono">{it.uid}</span>}
              actions={
                open > 0 ? (
                  <Badge tone="warning">{open} açık</Badge>
                ) : (
                  <Badge tone="success">Tümü çözüldü</Badge>
                )
              }
            >
              <div className="grid gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
                <div className="space-y-3 lg:sticky lg:top-4 lg:self-start">
                  {token ? (
                    <WindowedVideo
                      lang="tr"
                      src={evalApi.mediaUrl(it.media.path, token)}
                      start={it.media.start}
                      end={it.media.end}
                    />
                  ) : (
                    !tokenError && <div className="aspect-video animate-pulse rounded-lg bg-slate-200/70" />
                  )}
                  {it.media.shots && (
                    <div className="text-xs leading-relaxed text-slate-500">
                      <span className="font-medium text-slate-600">Çekimler: </span>
                      {it.media.shots.map((s) => `${s.shot}: ${s.start.toFixed(1)}–${s.end.toFixed(1)} sn`).join(" · ")}
                    </div>
                  )}
                  <ContextBox context={it.context} lang="tr" />
                </div>
                <div className="space-y-3">
                  {it.disagreements.map((d) => {
                    const key = `${it.uid}:${d.indicator}:${d.unit}`;
                    return (
                      <div
                        key={key}
                        className={
                          d.consensus
                            ? "rounded-lg p-4 ring-1 ring-inset ring-slate-200"
                            : "rounded-lg bg-amber-50/40 p-4 ring-1 ring-inset ring-amber-200"
                        }
                      >
                        <div className="mb-1 flex items-start justify-between gap-3">
                          <span className="text-sm font-semibold text-slate-900">
                            {d.indicator}
                            {d.unit ? <span className="font-normal text-slate-500"> · çekim {d.unit}</span> : null}
                          </span>
                          {d.consensus ? <Badge tone="success">Çözüldü</Badge> : <Badge tone="warning">Açık</Badge>}
                        </div>
                        {d.text && <div className="mb-3 text-xs leading-relaxed text-slate-500">{d.text}</div>}
                        <div className="mb-3 flex flex-wrap gap-2 text-xs">
                          {Object.entries(d.answers).map(([code, a]) => (
                            <span key={code} className="rounded-md bg-slate-100 px-2 py-1 text-slate-600">
                              {code}: <b className="text-slate-900">{a.replace(/_/g, " ")}</b>
                            </span>
                          ))}
                        </div>
                        <OptionGroup
                          name={key}
                          size="sm"
                          options={d.options}
                          value={d.consensus ?? undefined}
                          onChange={(a) => void choose(it.uid, d.indicator, d.unit, a)}
                        />
                        <Input
                          className="mt-3"
                          placeholder="Not (isteğe bağlı, sonraki seçimle kaydedilir)"
                          value={notes[key] ?? d.note ?? ""}
                          onChange={(e) => setNotes({ ...notes, [key]: e.target.value })}
                        />
                      </div>
                    );
                  })}
                </div>
              </div>
            </Card>
          );
        })
      )}
    </div>
  );
}
