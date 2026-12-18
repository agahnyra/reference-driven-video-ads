"use client";

import { useParams } from "next/navigation";
import { useState } from "react";
import { fmtDuration } from "@/components/evaluation";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Card,
  Checkbox,
  EmptyState,
  ErrorBox,
  Loading,
  PageHeader,
  Select,
  Stat,
  Table,
  Td,
  Th,
} from "@/components/ui";
import { evalApi, errorMessage, fmt, type Analysis, type Rq1Analysis, type Rq2Analysis, type SampleDetail } from "@/lib/evalApi";
import { useLoad } from "@/lib/useLoad";

const EXPORTS: Record<string, string[]> = {
  rq1: ["results", "summary", "items", "codings", "consensus", "model_answers"],
  rq2: ["results", "pairs", "edits", "ratings"],
};

const ITEM_TYPE_LABEL: Record<string, string> = { clip: "Klip", reference: "Referans" };

const VERDICT_LABEL: Record<string, string> = { non_inferior: "aşağı değil", inconclusive: "sonuçsuz" };

const pct = (v: number | null) => (v === null ? "–" : `%${Math.round(v * 100)}`);
const catLabel = (c: string) => (c === "all" ? "tümü (betimsel)" : c);

const flushTable = "rounded-none shadow-none ring-0";

/** Analysis results (T3.7): RQ1 kappa per indicator and category; RQ2 non-inferiority, ICC, median time. */
export default function ResultsPage() {
  const { id } = useParams<{ id: string }>();
  const sampleId = Number(id);
  const toast = useToast();
  const sample = useLoad<SampleDetail>(() => evalApi.getSample(sampleId), [sampleId]);
  const [ci, setCi] = useState(false);
  const analysis = useLoad<Analysis>(() => evalApi.analysis(sampleId, ci), [sampleId, ci]);
  const [downloading, setDownloading] = useState<string | null>(null);
  const kind = sample.data?.kind;

  async function download(t: string) {
    setDownloading(t);
    try {
      await evalApi.downloadCsv(sampleId, t);
    } catch (err) {
      toast.error("CSV indirilemedi", errorMessage(err));
    } finally {
      setDownloading(null);
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        breadcrumbs={[
          { label: "Değerlendirme", href: "/evaluation" },
          { label: `Örneklem #${sampleId}`, href: `/evaluation/${sampleId}` },
          { label: "Sonuçlar" },
        ]}
        title={sample.data ? `Sonuçlar · ${sample.data.name}` : "Sonuçlar"}
        subtitle={
          <span title="§3.7">
            Sonuçlar kategori bazında raporlanır ve genellenmez; model sürümü sabittir ve kaydedilir.
          </span>
        }
        meta={kind && <Badge tone="accent">{kind.toUpperCase()}</Badge>}
      />
      <ErrorBox message={sample.error} onRetry={() => void sample.reload()} />
      <ErrorBox message={analysis.error} onRetry={() => void analysis.reload()} />

      {kind && (
        <Card title="CSV dışa aktarımları" icon="download">
          <div className="flex flex-wrap gap-2">
            {EXPORTS[kind].map((t) => (
              <Button
                key={t}
                size="sm"
                variant="secondary"
                icon="download"
                loading={downloading === t}
                onClick={() => void download(t)}
              >
                {t}.csv
              </Button>
            ))}
          </div>
          <p className="mt-3 text-xs text-slate-500">
            Rapor tabloları ve şekilleri için:{" "}
            <code className="rounded bg-slate-100 px-1">python -m app.evaluation.report --rq1 ID --rq2 ID</code> (bkz.
            evaluation/README.md).
          </p>
        </Card>
      )}

      {analysis.loading && !analysis.data ? (
        <Loading label="Hesaplanıyor…" />
      ) : analysis.data?.kind === "rq1" ? (
        <Rq1View a={analysis.data} ci={ci} setCi={setCi} recomputing={analysis.loading} />
      ) : analysis.data?.kind === "rq2" ? (
        <Rq2View a={analysis.data} />
      ) : null}
    </div>
  );
}

function Notes({ notes }: { notes: string[] }) {
  if (notes.length === 0) return null;
  return (
    <ul className="list-disc space-y-0.5 border-t border-slate-100 px-5 py-3 pl-9 text-xs text-slate-500">
      {notes.map((n) => (
        <li key={n}>{n}</li>
      ))}
    </ul>
  );
}

function Rq1View({
  a,
  ci,
  setCi,
  recomputing,
}: {
  a: Rq1Analysis;
  ci: boolean;
  setCi: (v: boolean) => void;
  recomputing: boolean;
}) {
  const cats = a.summary.map((s) => s.category);
  const [cat, setCat] = useState(cats[0] ?? "all");
  const rows = a.rows.filter((r) => r.category === cat);
  return (
    <>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Öğe" value={a.items} hint={`kodlayıcılar: ${a.coders.join(", ") || "–"}`} icon="list" />
        <Stat
          label="Kodlama ilerlemesi"
          value={
            <span className="text-lg">
              {Object.entries(a.coding_progress)
                .map(([c, n]) => `${c} ${n}`)
                .join(" · ") || "–"}
            </span>
          }
          icon="users"
        />
        <Stat
          label="Uzlaşı bekleyen"
          value={a.pending_consensus_units}
          hint="etiketsiz anlaşmazlık"
          tone={a.pending_consensus_units > 0 ? "warning" : "success"}
          icon="clock"
        />
        <Stat label="Hedef" value={`κ ≥ ${a.target}`} hint="Landis and Koch (1977)" icon="target" />
      </div>

      <Card title="Kategori bazında özet" icon="chart" bodyClassName="p-0">
        <Table className={flushTable}>
          <thead>
            <tr>
              <Th>Kategori</Th>
              <Th className="text-right">İndikatör</Th>
              <Th className="text-right">Değerlendirilebilir</Th>
              <Th className="text-right">Hedefi karşılayan</Th>
              <Th className="text-right">Medyan κ model–uzlaşı</Th>
              <Th className="text-right">Medyan κ kodlayıcılar</Th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {a.summary.map((s) => (
              <tr key={s.category} className="hover:bg-slate-50/60">
                <Td className="font-medium">{catLabel(s.category)}</Td>
                <Td className="text-right tabular-nums">{s.indicators}</Td>
                <Td className="text-right tabular-nums">{s.evaluable}</Td>
                <Td className="text-right tabular-nums">{s.meeting_target}</Td>
                <Td className="text-right font-semibold tabular-nums">{fmt(s.median_kappa_model)}</Td>
                <Td className="text-right tabular-nums">{fmt(s.median_kappa_intercoder)}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      </Card>

      <Card
        title="İndikatör bazında"
        icon="sliders"
        actions={
          <>
            <Select value={cat} onChange={(e) => setCat(e.target.value)} className="w-56" aria-label="Kategori">
              {cats.map((c) => (
                <option key={c} value={c}>
                  {catLabel(c)}
                </option>
              ))}
            </Select>
            <Checkbox checked={ci} onChange={setCi} disabled={recomputing} label="Bootstrap %95 GA" />
          </>
        }
        bodyClassName="p-0"
      >
        {rows.length === 0 ? (
          <EmptyState icon="chart" title="Bu kategori için satır yok" />
        ) : (
          <Table className={flushTable}>
            <thead>
              <tr>
                <Th>Öğe</Th>
                <Th>İndikatör</Th>
                <Th>Ölçü</Th>
                <Th className="text-right">n</Th>
                <Th className="text-right">κ kodlayıcılar</Th>
                <Th className="text-right">Uyum kodlayıcılar</Th>
                <Th className="text-right">κ model</Th>
                {ci && <Th>%95 GA</Th>}
                <Th className="text-right">Uyum model</Th>
                <Th className="text-right">Yaygınlık (uzlaşı · model)</Th>
                <Th className="text-right">PABAK model</Th>
                <Th>Hedef</Th>
                <Th>Bant</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {rows.map((r) => (
                <tr key={`${r.item_type}-${r.indicator}`} className="hover:bg-slate-50/60">
                  <Td className="text-xs">{ITEM_TYPE_LABEL[r.item_type] ?? r.item_type}</Td>
                  <Td className="font-medium">{r.indicator}</Td>
                  <Td className="text-xs text-slate-500">{r.measure}</Td>
                  <Td className="text-right tabular-nums">{r.n_model}</Td>
                  <Td className="text-right tabular-nums">{fmt(r.kappa_intercoder)}</Td>
                  <Td className="text-right tabular-nums">{pct(r.agreement_intercoder)}</Td>
                  <Td className="text-right font-semibold tabular-nums">{fmt(r.kappa_model)}</Td>
                  {ci && (
                    <Td className="whitespace-nowrap text-xs tabular-nums">
                      {fmt(r.kappa_model_ci_low)}–{fmt(r.kappa_model_ci_high)}
                    </Td>
                  )}
                  <Td className="text-right tabular-nums">{pct(r.agreement_model)}</Td>
                  <Td className="whitespace-nowrap text-right text-xs tabular-nums">
                    {pct(r.prevalence_consensus ?? null)}
                    {r.majority_option ? <span className="text-slate-400"> {r.majority_option}</span> : null}
                    {r.prevalence_model != null ? (
                      <span className="text-slate-400"> · m {pct(r.prevalence_model)}</span>
                    ) : null}
                  </Td>
                  <Td className="text-right tabular-nums">{fmt(r.pabak_model ?? null)}</Td>
                  <Td>
                    {r.meets_target === null ? (
                      <span className="text-xs text-slate-400">tanımsız</span>
                    ) : r.meets_target ? (
                      <Badge tone="success">karşılandı</Badge>
                    ) : (
                      <Badge tone="danger">karşılanmadı</Badge>
                    )}
                  </Td>
                  <Td className="text-xs">{r.band ?? "–"}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
        <Notes notes={a.notes} />
      </Card>
    </>
  );
}

function Rq2View({ a }: { a: Rq2Analysis }) {
  const primary = a.results.find((r) => r.primary);
  const ni = primary?.noninferiority;
  return (
    <>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label="Karar (tüm brief'ler)"
          value={<span title={ni?.verdict}>{ni ? VERDICT_LABEL[ni.verdict] ?? ni.verdict : "–"}</span>}
          hint={ni ? `p = ${fmt(ni.p, 4)}, Δ = ${a.margin}` : "En az 2 brief'in puanlanması gerekir"}
          tone={ni ? (ni.verdict === "non_inferior" ? "success" : "warning") : "neutral"}
          icon="target"
        />
        <Stat
          label="Ortalama fark (otomatik − manuel)"
          value={fmt(ni?.mean_diff)}
          hint={ni ? `%${Math.round(ni.ci_level * 100)} GA ${fmt(ni.ci_low)} – ${fmt(ni.ci_high)}` : undefined}
          icon="chart"
        />
        <Stat
          label={a.icc.form}
          value={fmt(a.icc.values?.[a.icc.form] ?? null)}
          hint={`${a.icc.raters_complete}/${a.icc.raters} puanlayıcı tamamladı`}
          icon="users"
        />
        <Stat
          label="Video başına medyan süre"
          value={fmtDuration(primary?.median_auto_seconds)}
          hint={`manuel: ${fmtDuration(primary?.median_manual_seconds)}`}
          icon="clock"
        />
      </div>

      <Card title="Kategori bazında sonuçlar" icon="chart" bodyClassName="p-0">
        <Table className={flushTable}>
          <thead>
            <tr>
              <Th>Kategori</Th>
              <Th className="text-right">Brief</Th>
              <Th className="text-right">Ort. otomatik</Th>
              <Th className="text-right">Ort. manuel</Th>
              <Th className="text-right">Fark</Th>
              <Th>GA (1−2α)</Th>
              <Th>t (df)</Th>
              <Th className="text-right">p</Th>
              <Th>Karar</Th>
              <Th>Medyan otomatik</Th>
              <Th>Medyan manuel</Th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {a.results.map((r) => {
              const n = r.noninferiority;
              return (
                <tr key={r.category} className="hover:bg-slate-50/60">
                  <Td className="font-medium">
                    {r.category}
                    {r.primary ? (
                      <Badge tone="accent" className="ml-1.5">
                        birincil
                      </Badge>
                    ) : null}
                  </Td>
                  <Td className="text-right tabular-nums">{r.briefs}</Td>
                  <Td className="text-right tabular-nums">{fmt(r.mean_auto)}</Td>
                  <Td className="text-right tabular-nums">{fmt(r.mean_manual)}</Td>
                  <Td className="text-right font-semibold tabular-nums">{fmt(n?.mean_diff)}</Td>
                  <Td className="whitespace-nowrap text-xs tabular-nums">{n ? `${fmt(n.ci_low)} – ${fmt(n.ci_high)}` : "–"}</Td>
                  <Td className="whitespace-nowrap tabular-nums">{n ? `${fmt(n.t)} (${n.df})` : "–"}</Td>
                  <Td className="text-right tabular-nums">{n ? fmt(n.p, 4) : "–"}</Td>
                  <Td>
                    {n ? (
                      <Badge tone={n.verdict === "non_inferior" ? "success" : "warning"} title={n.verdict}>
                        {VERDICT_LABEL[n.verdict] ?? n.verdict}
                      </Badge>
                    ) : (
                      "–"
                    )}
                  </Td>
                  <Td className="whitespace-nowrap">{fmtDuration(r.median_auto_seconds)}</Td>
                  <Td className="whitespace-nowrap">{fmtDuration(r.median_manual_seconds)}</Td>
                </tr>
              );
            })}
          </tbody>
        </Table>
        <Notes notes={a.notes} />
      </Card>

      <Card title="Puanlayıcı güvenirliği ve ilerleme" icon="users">
        <p className="text-sm tabular-nums text-slate-800">
          {a.icc.values
            ? Object.entries(a.icc.values)
                .map(([k, v]) => `${k} = ${fmt(v)}`)
                .join(" · ")
            : "ICC için her kurguyu puanlayan en az iki puanlayıcı gerekir."}
        </p>
        <p className="mt-2 text-xs text-slate-500">
          Puanlayıcı başına puanlama:{" "}
          {Object.entries(a.rating_progress)
            .map(([c, n]) => `${c} ${n}/${a.icc.edits}`)
            .join(" · ") || "–"}
        </p>
      </Card>

      <Card title="Çiftler (brief başına bir satır)" icon="layers" bodyClassName="p-0">
        {a.pairs.length === 0 ? (
          <EmptyState icon="film" title="Henüz kurgu yok" />
        ) : (
          <Table className={flushTable}>
            <thead>
              <tr>
                <Th>Brief</Th>
                <Th>Kategori</Th>
                <Th className="text-right">Otomatik ort. (n)</Th>
                <Th className="text-right">Manuel ort. (n)</Th>
                <Th className="text-right">Fark</Th>
                <Th>Süre otomatik</Th>
                <Th>Süre manuel</Th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {a.pairs.map((p) => (
                <tr key={p.brief_id} className="hover:bg-slate-50/60">
                  <Td className="tabular-nums">#{p.brief_id}</Td>
                  <Td>{p.category}</Td>
                  <Td className="text-right tabular-nums">
                    {fmt(p.auto_mean)} <span className="text-slate-400">({p.auto_n})</span>
                  </Td>
                  <Td className="text-right tabular-nums">
                    {fmt(p.manual_mean)} <span className="text-slate-400">({p.manual_n})</span>
                  </Td>
                  <Td className="text-right font-semibold tabular-nums">{fmt(p.diff)}</Td>
                  <Td className="whitespace-nowrap">{fmtDuration(p.auto_seconds)}</Td>
                  <Td className="whitespace-nowrap">{fmtDuration(p.manual_seconds)}</Td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
    </>
  );
}
