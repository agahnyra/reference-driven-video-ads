"use client";

// Editor brief sheet (RQ2, report §3.6): the printable page given to the
// manual editor. It shows verbatim the brief text and project information the system receives (purpose,
// target_audience, avoid; PROJECT.description, PROJECT.facts), so the automatic / manual comparison stays fair.
// No competitor media, names or accounts and no reference material appear here (R9, report §3.4).

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState, type ReactNode } from "react";
import { Icon } from "@/components/icons";
import { useMediaToken } from "@/components/media";
import { Button, ErrorBox, Loading } from "@/components/ui";
import { DEFAULT_LANGUAGE, api, mediaApi, type BrandKit, type Brief, type EndCardKit, type Project } from "@/lib/api";
import { CHANNEL_LABEL, GOAL_HINT, GOAL_LABEL, LANGUAGE_LABEL, label } from "@/lib/labels";
import { useLoad } from "@/lib/useLoad";

interface SheetData {
  brief: Brief;
  project: Project;
  brandKit: BrandKit | null;
  output: { aspect_ratio?: string; width?: number; height?: number } | null;
  versions: { name: string; version: string }[];
}

async function loadSheet(briefId: number): Promise<SheetData> {
  const brief = await api.getBrief(briefId);
  const [project, kit, render, ctx] = await Promise.all([
    api.getProject(brief.project_id),
    api.getBrandKit(brief.project_id).catch(() => null),
    api.getSettings("render").catch(() => null),
    api.getSettings("brief_context").catch(() => null),
  ]);
  return {
    brief,
    project,
    brandKit: kit?.brand_kit ?? null,
    output: (render?.items?.output?.value as SheetData["output"]) ?? null,
    versions: [
      ...(ctx ? [{ name: "brief_context.json", version: ctx.version }] : []),
      ...(render ? [{ name: "render.json", version: render.version }] : []),
    ],
  };
}

/** The texts the system and the editor both receive, in a fixed order: the basis of the sheet fingerprint. */
function verbatimTexts(b: Brief, p: Project) {
  return {
    product_name: b.product_name,
    brand_name: b.brand_name,
    goal: b.goal,
    language: b.language ?? DEFAULT_LANGUAGE,
    channels: b.channels,
    target_sec: b.target_sec,
    cta_text: b.cta_text ?? null,
    purpose: b.purpose ?? null,
    target_audience: b.target_audience ?? null,
    avoid: b.avoid ?? null,
    project_description: p.description ?? null,
    project_facts: p.facts ?? null,
  };
}

async function sha256(text: string): Promise<string | null> {
  try {
    const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
    return Array.from(new Uint8Array(buf), (x) => x.toString(16).padStart(2, "0")).join("");
  } catch {
    return null; // insecure context: no fingerprint
  }
}

const fmtStamp = (d: Date) =>
  d.toLocaleString("tr-TR", { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });

/** BRIEF / PROJECT updated_at (version stamp); "–" while an older API does not send it. */
const stamp = (iso?: string | null) => (iso ? fmtStamp(new Date(iso)) : "–");

export default function EditorSheetPage() {
  const params = useParams<{ id: string }>();
  const briefId = Number(params.id);
  const sheet = useLoad<SheetData>(() => loadSheet(briefId), [briefId]);
  const [generatedAt] = useState(() => new Date());
  const [hash, setHash] = useState<string | null>(null);
  const { token } = useMediaToken(sheet.data?.brief.project_id);

  useEffect(() => {
    if (!sheet.data) return;
    void sha256(JSON.stringify(verbatimTexts(sheet.data.brief, sheet.data.project))).then(setHash);
  }, [sheet.data]);

  if (sheet.loading && !sheet.data) return <Loading />;
  if (sheet.error || !sheet.data)
    return <ErrorBox message={sheet.error ?? "Brief bulunamadı."} onRetry={() => void sheet.reload()} />;

  const { brief: b, project: p, brandKit: kit, output, versions } = sheet.data;
  const ec: EndCardKit | null = kit?.end_card && typeof kit.end_card === "object" ? kit.end_card : null;
  // brand_kit.end_card is a bool (older kits) or an object; with `enabled` unset the edit style decides
  // (p5_render/style.py).
  const endCardFlag = typeof kit?.end_card === "boolean" ? kit.end_card : (ec?.enabled ?? null);
  const endCardText = endCardFlag === true ? "Açık" : endCardFlag === false ? "Kapalı" : "Marka kitinde belirtilmedi (kurgu stili belirler)";
  const facts = p.facts ?? [];
  const ratio = output?.aspect_ratio ?? null;

  return (
    <div>
      <style>{`
        @page { size: A4; margin: 14mm 14mm 16mm; }
        @media print {
          html, body { background: #fff !important; }
          .sheet { box-shadow: none !important; border: 0 !important; padding: 0 !important; max-width: none !important; }
          .sheet * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
          .sheet section { break-inside: avoid; }
        }
      `}</style>

      <div className="mb-5 flex flex-wrap items-center justify-between gap-3 print:hidden">
        <Link href={`/briefs/${b.brief_id}`} className="inline-flex items-center gap-1.5 text-sm text-slate-600 hover:text-indigo-700">
          <Icon name="arrowLeft" className="h-4 w-4" /> Brief #{b.brief_id}
        </Link>
        <div className="flex items-center gap-3">
          <span className="text-xs text-slate-500">A4, uygulama menüsü yazdırılmaz.</span>
          <Button icon="file" onClick={() => window.print()}>
            Yazdır / PDF
          </Button>
        </div>
      </div>

      <article className="sheet mx-auto max-w-[210mm] rounded-xl bg-white p-10 text-[13px] leading-relaxed text-slate-900 shadow-sm ring-1 ring-slate-200">
        <header className="border-b-2 border-slate-900 pb-3">
          <div className="text-[11px] font-semibold uppercase tracking-widest text-slate-500">
            Kurgucu brief sayfası · RQ2 manuel kurgu
          </div>
          <h1 className="mt-1 text-xl font-bold">
            Brief #{b.brief_id} · {b.product_name}
          </h1>
          <div className="mt-1 text-slate-600">
            Kategori: <b>{p.category?.name ?? `#${p.category_id}`}</b> · Proje: <b>{p.name}</b>
          </div>
        </header>

        <SheetSection title="1. Brief">
          <Grid>
            <Item label="Ürün adı">{b.product_name}</Item>
            <Item label="Marka adı">{b.brand_name}</Item>
            <Item label="Hedef">
              <b>{label(GOAL_LABEL, b.goal)}</b> — {GOAL_HINT[b.goal] ?? ""}
            </Item>
            <Item label="Kanallar">{b.channels.map((c) => label(CHANNEL_LABEL, c)).join(", ")}</Item>
            <Item label="Hedef süre">{b.target_sec} sn</Item>
            <Item label="Dil">
              <b>{label(LANGUAGE_LABEL, b.language ?? DEFAULT_LANGUAGE)}</b> — ekran yazıları, başlıklar, seslendirme ve altyazı
            </Item>
            <Item label="CTA metni">{b.cta_text ? <Verbatim text={b.cta_text} /> : <Empty />}</Item>
          </Grid>
        </SheetSection>

        <SheetSection title="2. Brief amacı" note="Sistemin aldığı metnin aynısıdır.">
          <Item label="Amaç / ana mesaj">{b.purpose ? <Verbatim text={b.purpose} /> : <Empty />}</Item>
          <Item label="Hedef kitle">{b.target_audience ? <Verbatim text={b.target_audience} /> : <Empty />}</Item>
          <Item label="Kaçınılacaklar">{b.avoid ? <Verbatim text={b.avoid} /> : <Empty />}</Item>
        </SheetSection>

        <SheetSection title="3. Proje bilgisi" note="Sistemin aldığı metnin aynısıdır.">
          <Item label="Proje / ürün açıklaması">{p.description ? <Verbatim text={p.description} /> : <Empty />}</Item>
          <Item label={`Doğrulanmış bilgiler (${facts.length})`}>
            {facts.length ? (
              <ol className="list-decimal space-y-0.5 pl-5">
                {facts.map((f, i) => (
                  <li key={i} className="whitespace-pre-wrap break-words">
                    {f}
                  </li>
                ))}
              </ol>
            ) : (
              <Empty text="Doğrulanmış bilgi yok: videoda somut ürün iddiası kullanılamaz." />
            )}
          </Item>
          <div className="rounded-md border border-amber-300 bg-amber-50 px-3 py-2 text-[12px] text-amber-900">
            <b>Ürün iddiaları:</b> videoda ürün hakkında yalnızca yukarıdaki doğrulanmış bilgiler iddia olarak kullanılabilir.
            Doğrulanmamış sağlık veya klinik iddia, rakip logosu ve lisanssız müzik kullanılamaz (R9, §3.4, §3.7).
          </div>
        </SheetSection>

        <SheetSection title="4. Marka kiti" note="Sistemin kurguya girdi olarak kullandığı öğeler.">
          {kit ? (
            <Grid>
              <Item label="Renkler">
                <span className="flex flex-wrap gap-3">
                  <Swatch name="Ana renk" hex={kit.primary_color} />
                  <Swatch name="Ana renk üstü yazı" hex={kit.on_primary_color} />
                  <Swatch name="İkincil renk" hex={kit.secondary_color} />
                </span>
              </Item>
              <Item label="Logo">
                {kit.logo_media_id ? (
                  token ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={mediaApi.fileUrl(kit.logo_media_id, token)}
                      alt="Logo"
                      className="h-12 w-auto rounded bg-slate-50 object-contain ring-1 ring-slate-200"
                    />
                  ) : (
                    <>Medya #{kit.logo_media_id}</>
                  )
                ) : (
                  <Empty text="Marka kitinde logo yok" />
                )}
              </Item>
              <Item label="Slogan (bitiş kartı)">{ec?.tagline ? <Verbatim text={ec.tagline} /> : <Empty />}</Item>
              <Item label="Bitiş kartı">
                {endCardText}
                {ec?.cta_text && (
                  <>
                    {" "}
                    · CTA: <Verbatim text={ec.cta_text} />
                  </>
                )}
                {ec?.platforms?.length ? <> · Platformlar: {ec.platforms.join(", ")}</> : null}
              </Item>
              <Item label="Giriş klibi">
                <ClipRef id={kit.intro_clip_id} token={token} />
              </Item>
              <Item label="Kapanış klibi">
                <ClipRef id={kit.outro_clip_id} token={token} />
              </Item>
            </Grid>
          ) : (
            <Empty text="Marka kiti okunamadı." />
          )}
        </SheetSection>

        <SheetSection title="5. Kurgucu için talimat">
          <ul className="list-disc space-y-1 pl-5">
            <li>Yalnızca bu projenin hakları onaylanmış kendi görüntülerini kullanın; başka kaynaktan görüntü eklemeyin.</li>
            <li>
              Hedef süre <b>{b.target_sec} sn</b>; format <b>{ratio ?? "–"}</b>
              {output?.width && output?.height ? ` (${output.width}×${output.height})` : ""}.
            </li>
            <li>
              Videodaki tüm yazı ve ses <b>{label(LANGUAGE_LABEL, b.language ?? DEFAULT_LANGUAGE)}</b> olmalı (ekran yazıları,
              başlıklar, seslendirme, altyazı).
            </li>
            <li>Brief ve proje metinlerini değiştirmeden kullanın; ürün iddiası yalnızca doğrulanmış bilgilerden gelir.</li>
            <li>Müzik ve ses yalnızca ticari kullanım lisansı olan kaynaktan; rakip logosu ya da içeriği yok.</li>
            <li>Üretim süresini ham görüntüye başladığınız andan son dosyaya kadar ölçün (§3.6.2).</li>
          </ul>
        </SheetSection>

        <footer className="mt-6 border-t border-slate-300 pt-2 text-[10.5px] leading-snug text-slate-500">
          <div>
            Sayfa oluşturulma: {fmtStamp(generatedAt)} · Brief son güncelleme: {stamp(b.updated_at)} · Proje bilgisi son
            güncelleme: {stamp(p.updated_at)}
          </div>
          <div>
            Metin özeti (SHA-256): <span className="font-mono">{hash ? hash.slice(0, 16) : "–"}</span>
            {versions.length > 0 && <> · Ayarlar: {versions.map((v) => `${v.name} ${v.version}`).join(", ")}</>}
          </div>
        </footer>
      </article>
    </div>
  );
}

function SheetSection({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <section className="mt-5">
      <h2 className="mb-2 flex items-baseline justify-between gap-3 border-b border-slate-200 pb-1 text-[13px] font-bold uppercase tracking-wide">
        {title}
        {note && <span className="text-[10.5px] font-normal normal-case tracking-normal text-slate-500">{note}</span>}
      </h2>
      <div className="space-y-2.5">{children}</div>
    </section>
  );
}

function Grid({ children }: { children: ReactNode }) {
  return <div className="grid grid-cols-2 gap-x-6 gap-y-2.5">{children}</div>;
}

function Item({ label: l, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="text-[10.5px] font-semibold uppercase tracking-wide text-slate-500">{l}</div>
      <div className="mt-0.5 break-words">{children}</div>
    </div>
  );
}

function Verbatim({ text }: { text: string }) {
  return <span className="whitespace-pre-wrap">{text}</span>;
}

function Empty({ text = "Belirtilmedi" }: { text?: string }) {
  return <span className="text-slate-400">{text}</span>;
}

function Swatch({ name, hex }: { name: string; hex?: string | null }) {
  if (!hex) return null;
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className="inline-block h-4 w-4 rounded ring-1 ring-slate-300" style={{ backgroundColor: hex }} />
      <span>
        {name} <span className="font-mono text-[11px]">{hex}</span>
      </span>
    </span>
  );
}

function ClipRef({ id, token }: { id?: number | null; token: string | null }) {
  if (!id) return <Empty text="Yok" />;
  return (
    <span className="inline-flex items-center gap-2">
      {token && (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={mediaApi.thumbUrl(id, token)} alt="" className="h-12 w-auto rounded ring-1 ring-slate-200" />
      )}
      <span>Klip #{id}</span>
    </span>
  );
}
