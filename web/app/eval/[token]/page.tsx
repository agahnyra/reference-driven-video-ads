"use client";

// Participant screens: a pseudonymous coder or rater opens a signed link. No app account,
// no sidebar, no names. Coders never see the model's answers; raters never see which edit is automatic.
// The wording on this page (consent, instructions, questions, answer options) is part of the research protocol:
// restyle only, never reword.

import { useParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { ContextBox, OptionGroup, ProgressBar, ProtocolBox, WindowedVideo } from "@/components/evaluation";
import { Icon, type IconName } from "@/components/icons";
import { Button, Callout, ErrorBox, Loading, SuccessBox, cx } from "@/components/ui";
import { evalApi, errorMessage, type CodingItem, type ParticipantSession, type Question, type RatingItem } from "@/lib/evalApi";

/** Plain white panel (the app Card, without the admin header styling). */
function Panel({ title, children, className }: { title?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cx("rounded-2xl bg-white shadow-sm ring-1 ring-slate-200", className)}>
      {title && (
        <header className="border-b border-slate-100 px-5 py-4 sm:px-6">
          <h2 className="text-base font-semibold text-slate-900">{title}</h2>
        </header>
      )}
      <div className="px-5 py-5 sm:px-6">{children}</div>
    </section>
  );
}

/** Centred end/status message. */
function Notice({ icon, children }: { icon: IconName; children: ReactNode }) {
  return (
    <Panel className="mx-auto max-w-xl">
      <div className="flex flex-col items-center py-4 text-center">
        <span
          className={cx(
            "mb-3 flex h-12 w-12 items-center justify-center rounded-full ring-1",
            icon === "check" ? "bg-emerald-50 text-emerald-600 ring-emerald-200" : "bg-slate-100 text-slate-500 ring-slate-200",
          )}
        >
          <Icon name={icon} className="h-6 w-6" />
        </span>
        <p className="text-base text-slate-800">{children}</p>
      </div>
    </Panel>
  );
}

export default function ParticipantPage() {
  const { token: raw } = useParams<{ token: string }>();
  const token = decodeURIComponent(raw);
  const [session, setSession] = useState<ParticipantSession | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setSession(await evalApi.session(token));
      setError(null);
    } catch (err) {
      setError(errorMessage(err));
    }
  }, [token]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="min-h-full bg-slate-50">
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-6 gap-y-2 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-indigo-600 text-white">
              <Icon name="play" className="h-4 w-4" />
            </span>
            <div>
              <div className="text-sm font-semibold text-slate-900">Video evaluation</div>
              <div className="text-xs text-slate-500">Boğaziçi University · MIS492 capstone</div>
            </div>
          </div>
          {session && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-slate-600">
              <span>
                Participant <b className="text-slate-900">{session.code}</b> · {session.role}
              </span>
              <ProgressBar done={session.progress.done} total={session.progress.total} />
            </div>
          )}
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6 sm:py-8">
        <ErrorBox message={error} />
        {!session && !error && (
          <div className="mx-auto max-w-xl">
            <Loading />
          </div>
        )}
        {session && !session.consented && <Consent token={token} session={session} onDone={setSession} />}
        {session && session.consented && session.status !== "open" && (
          <Notice icon="info">This evaluation is not open at the moment. Thank you for your help.</Notice>
        )}
        {session && session.consented && session.status === "open" && session.role === "coder" && (
          <Coder token={token} onProgress={load} />
        )}
        {session && session.consented && session.status === "open" && session.role === "rater" && (
          <Rater token={token} session={session} onProgress={load} />
        )}
      </main>
    </div>
  );
}

/** Large, fully clickable checkbox row for the consent form. */
function ConsentCheck({
  checked,
  onChange,
  children,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  children: ReactNode;
}) {
  return (
    <label
      className={cx(
        "flex cursor-pointer items-start gap-3 rounded-xl px-4 py-3.5 text-sm ring-1 ring-inset transition-colors",
        checked ? "bg-indigo-50 ring-indigo-300" : "bg-white ring-slate-200 hover:bg-slate-50",
      )}
    >
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="mt-0.5 h-5 w-5 shrink-0 rounded border-slate-300 text-indigo-600 focus:ring-indigo-600"
      />
      <span className="text-slate-800">{children}</span>
    </label>
  );
}

function Consent({
  token,
  session,
  onDone,
}: {
  token: string;
  session: ParticipantSession;
  onDone: (s: ParticipantSession) => void;
}) {
  const [accept, setAccept] = useState(false);
  const [declaration, setDeclaration] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  return (
    <Panel title="Informed consent" className="mx-auto max-w-2xl">
      <div className="max-h-[55vh] overflow-y-auto rounded-xl bg-slate-50 px-4 py-3 ring-1 ring-inset ring-slate-200">
        <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-700">{session.consent.text}</p>
      </div>
      <div className="mt-5 space-y-3">
        <ConsentCheck checked={accept} onChange={setAccept}>
          I have read the information above and agree to take part voluntarily.
        </ConsentCheck>
        <ConsentCheck checked={declaration} onChange={setDeclaration}>
          {session.consent.declaration}
        </ConsentCheck>
      </div>
      <div className="mt-5">
        <ErrorBox message={error} />
        <Button
          size="lg"
          className="w-full sm:w-auto sm:min-w-[10rem]"
          iconRight="arrowRight"
          loading={busy}
          disabled={!accept || !declaration}
          onClick={async () => {
            setBusy(true);
            try {
              onDone(await evalApi.consent(token, accept, declaration));
            } catch (err) {
              setError(errorMessage(err));
            } finally {
              setBusy(false);
            }
          }}
        >
          Start
        </Button>
      </div>
      <p className="mt-4 text-xs text-slate-500">Consent version {session.consent.version}</p>
    </Panel>
  );
}

// --------------------------------------------------------------------------- coder
function Coder({ token, onProgress }: { token: string; onProgress: () => Promise<void> }) {
  const [item, setItem] = useState<CodingItem | null>(null);
  const [finished, setFinished] = useState(false);
  const [list, setList] = useState<{ uid: string; position: number; done: boolean }[]>([]);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [roles, setRoles] = useState<Record<string, string>>({});
  const [seek, setSeek] = useState<{ t: number; n: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const show = (it: CodingItem | null) => {
    setItem(it);
    setAnswers(it?.answers ?? {});
    setRoles(it?.shot_roles ?? {});
    setSeek(null);
    if (typeof window !== "undefined") window.scrollTo({ top: 0 });
  };

  const refreshList = useCallback(async () => {
    setList(await evalApi.coderItems(token));
  }, [token]);

  const next = useCallback(async () => {
    try {
      const r = await evalApi.next<CodingItem>(token);
      setFinished(r.done);
      show(r.item);
      await refreshList();
    } catch (err) {
      setError(errorMessage(err));
    }
  }, [token, refreshList]);

  useEffect(() => {
    void next();
  }, [next]);

  const grouped = useMemo(() => {
    const g: [string, Question[]][] = [];
    for (const q of item?.questions ?? []) {
      const last = g[g.length - 1];
      if (last && last[0] === q.group) last[1].push(q);
      else g.push([q.group, [q]]);
    }
    return g;
  }, [item]);

  const missing = (item?.questions ?? []).filter((q) =>
    q.per_shot ? (item?.media.shots ?? []).some((s) => !roles[String(s.shot)]) : !answers[q.key],
  ).length;

  async function save() {
    if (!item) return;
    setBusy(true);
    setError(null);
    try {
      await evalApi.saveCoding(token, item.uid, answers, roles);
      setSaved(`Item ${item.position} saved.`);
      await onProgress();
      await next();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  const mediaSrc = item ? evalApi.mediaUrl(item.media.path, token) : "";

  return (
    <div className="space-y-5">
      <Callout tone="info">
        Answer every question from what is visible in the clip, using the fixed answers. Work on your own; disagreements
        are discussed later with the other coder. You can return to earlier items from the list below.
      </Callout>
      <ErrorBox message={error} />
      <SuccessBox message={saved} />
      {finished && !item && (
        <Notice icon="check">All items are coded. Thank you! You can still revise an item from the list.</Notice>
      )}
      {item && (
        <>
          <ProtocolBox text={item.protocol} />
          <div className="grid gap-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-6">
            <div className="space-y-3 lg:sticky lg:top-24 lg:self-start">
              <Panel title={`Item ${item.position} of ${item.total} · ${item.item_type === "clip" ? "clip" : "whole ad"}`}>
                <WindowedVideo src={mediaSrc} start={item.media.start} end={item.media.end} seekTo={seek} />
                <div className="mt-4">
                  <ContextBox context={item.context} />
                </div>
              </Panel>
            </div>
            <div className="space-y-4">
              {grouped.map(([group, qs]) => (
                <Panel key={group} title={group.replace(/_/g, " ")}>
                  <div className="divide-y divide-slate-100">
                    {qs.map((q) =>
                      q.per_shot ? (
                        <div key={q.key} className="py-4 first:pt-0 last:pb-0">
                          <div className="mb-3 text-sm leading-relaxed text-slate-900">{q.text}</div>
                          <div className="space-y-3">
                            {(item.media.shots ?? []).map((s) => (
                              <div
                                key={s.shot}
                                className="rounded-xl bg-slate-50 p-3 ring-1 ring-inset ring-slate-200 sm:flex sm:items-center sm:gap-3"
                              >
                                <button
                                  type="button"
                                  className="mb-2 inline-flex min-h-9 items-center gap-1.5 rounded-lg px-2 text-left text-xs font-medium text-indigo-700 hover:bg-indigo-50 sm:mb-0 sm:w-44 sm:shrink-0"
                                  onClick={() => setSeek({ t: s.start, n: Date.now() })}
                                >
                                  <Icon name="play" className="h-3.5 w-3.5 shrink-0" />
                                  Shot {s.shot} · {s.start.toFixed(1)}–{s.end.toFixed(1)} s
                                </button>
                                <OptionGroup
                                  name={`${item.uid}-shot-${s.shot}`}
                                  options={q.options}
                                  value={roles[String(s.shot)]}
                                  onChange={(v) => setRoles({ ...roles, [String(s.shot)]: v })}
                                />
                              </div>
                            ))}
                          </div>
                        </div>
                      ) : (
                        <div key={q.key} className="py-4 first:pt-0 last:pb-0">
                          <div className="mb-3 text-sm leading-relaxed text-slate-900">
                            <span className="font-mono text-xs text-slate-500">{q.key}</span> — {q.text}
                          </div>
                          <OptionGroup
                            name={`${item.uid}-${q.key}`}
                            options={q.options}
                            value={answers[q.key]}
                            onChange={(v) => setAnswers({ ...answers, [q.key]: v })}
                          />
                        </div>
                      ),
                    )}
                  </div>
                </Panel>
              ))}
              <div className="sticky bottom-0 -mx-4 flex flex-col gap-2 border-t border-slate-200 bg-white/95 px-4 py-3 backdrop-blur sm:static sm:mx-0 sm:flex-row sm:items-center sm:gap-3 sm:border-0 sm:bg-transparent sm:p-0 sm:backdrop-blur-none">
                <Button
                  size="lg"
                  className="w-full sm:w-auto"
                  iconRight="arrowRight"
                  loading={busy}
                  onClick={() => void save()}
                  disabled={busy || missing > 0}
                >
                  Save and continue
                </Button>
                {missing > 0 && <span className="text-center text-sm text-slate-500 sm:text-left">{missing} question(s) left</span>}
              </div>
            </div>
          </div>
        </>
      )}
      {list.length > 0 && (
        <Panel title="Your items">
          <div className="flex flex-wrap gap-2">
            {list.map((x) => (
              <button
                key={x.uid}
                type="button"
                onClick={async () => {
                  try {
                    show(await evalApi.coderItem(token, x.uid));
                  } catch (err) {
                    setError(errorMessage(err));
                  }
                }}
                className={cx(
                  "h-11 w-11 rounded-lg text-sm font-medium tabular-nums ring-1 ring-inset transition-colors",
                  "focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-600",
                  item?.uid === x.uid
                    ? "bg-indigo-600 text-white ring-indigo-600"
                    : x.done
                      ? "bg-emerald-50 text-emerald-800 ring-emerald-200 hover:bg-emerald-100"
                      : "bg-white text-slate-600 ring-slate-200 hover:bg-slate-50",
                )}
                title={x.done ? "coded" : "not coded yet"}
              >
                {x.position}
              </button>
            ))}
          </div>
        </Panel>
      )}
    </div>
  );
}

// --------------------------------------------------------------------------- rater
function Rater({
  token,
  session,
  onProgress,
}: {
  token: string;
  session: ParticipantSession;
  onProgress: () => Promise<void>;
}) {
  const [item, setItem] = useState<RatingItem | null>(null);
  const [finished, setFinished] = useState(false);
  const [watched, setWatched] = useState(false);
  const [score, setScore] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const scale = session.scale;

  const next = useCallback(async () => {
    try {
      const r = await evalApi.next<RatingItem>(token);
      setFinished(r.done);
      setItem(r.item);
      setWatched(false);
      setScore(null);
    } catch (err) {
      setError(errorMessage(err));
    }
  }, [token]);

  useEffect(() => {
    void next();
  }, [next]);

  async function submit() {
    if (!item || score === null) return;
    setBusy(true);
    setError(null);
    try {
      await evalApi.rate(token, item.uid, score);
      await onProgress();
      await next();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  if (!scale) return <Loading />;
  const values = Array.from({ length: scale.max - scale.min + 1 }, (_, i) => scale.min + i);

  return (
    <div className="space-y-5">
      <Callout tone="info">
        Watch each video to the end, then rate it on its own. The videos come in a random order chosen for you; you cannot
        go back to earlier videos.
      </Callout>
      <ErrorBox message={error} />
      {finished && !item && <Notice icon="check">All videos are rated. Thank you for your help!</Notice>}
      {item && (
        <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:gap-6">
          <Panel title={`Video ${item.position} of ${item.total}`} className="lg:sticky lg:top-24 lg:self-start">
            <WindowedVideo src={evalApi.mediaUrl(item.media.path, token)} onEnded={() => setWatched(true)} />
          </Panel>
          <Panel title={scale.question}>
            <div className="space-y-2" role="radiogroup">
              {values.map((v) => (
                <label
                  key={v}
                  className={cx(
                    "flex min-h-12 items-center gap-3 rounded-xl px-4 py-3 text-sm ring-1 ring-inset transition-colors",
                    "has-[:focus-visible]:outline has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-indigo-600",
                    score === v ? "bg-indigo-50 ring-2 ring-indigo-600" : "bg-white ring-slate-200",
                    watched ? "cursor-pointer hover:bg-slate-50" : "cursor-not-allowed opacity-60",
                  )}
                >
                  <input
                    type="radio"
                    name="score"
                    value={v}
                    disabled={!watched}
                    checked={score === v}
                    onChange={() => setScore(v)}
                    className="h-4 w-4 shrink-0 border-slate-300 text-indigo-600 focus:ring-indigo-600"
                  />
                  <b
                    className={cx(
                      "flex h-8 w-8 shrink-0 items-center justify-center rounded-lg tabular-nums",
                      score === v ? "bg-indigo-600 text-white" : "bg-slate-100 text-slate-800",
                    )}
                  >
                    {v}
                  </b>
                  <span className="text-slate-700">{scale.anchors[String(v)] ?? ""}</span>
                </label>
              ))}
            </div>
            {!watched && (
              <p className="mt-3 flex items-center gap-1.5 text-xs text-slate-500">
                <Icon name="lock" className="h-3.5 w-3.5 shrink-0" />
                The scale unlocks after the video has played to the end.
              </p>
            )}
            <Button
              size="lg"
              className="mt-5 w-full sm:w-auto"
              iconRight="arrowRight"
              loading={busy}
              onClick={() => void submit()}
              disabled={busy || score === null}
            >
              Submit and continue
            </Button>
          </Panel>
        </div>
      )}
    </div>
  );
}
