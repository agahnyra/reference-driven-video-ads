"use client";

// Turkish presentation of rule issues whose code message needs explaining to the user. The code's own message
// stays visible underneath, so the warning remains traceable to the rule (R8).
// fact_check (rule `unsupported_number`): a number in generated copy that appears nowhere in the
// brief, the project information, the CTA or the product / brand name. The code never fixes it; the user does.

import Link from "next/link";

const FACT_CHECK_RULES = new Set(["fact_check", "unsupported_number"]);

/** The flagged number: the issue's `token` when sent, else the quoted token at the start of the code message. */
function factToken(message: string, token?: unknown): string | null {
  if (typeof token === "string" && token) return token;
  return message.match(/'([^']+)'/)?.[1] ?? null;
}

/** Issue message: a Turkish explanation for known rules (plus the code message), otherwise the message as is. */
export function IssueMessage({
  rule,
  message,
  token,
  projectId,
}: {
  rule: string;
  message: string;
  token?: unknown;
  projectId?: number | null;
}) {
  if (!FACT_CHECK_RULES.has(rule)) return <>{message}</>;
  const t = factToken(message, token);
  return (
    <span className="block">
      <span className="font-semibold">Doğrulanmamış bilgi:</span>{" "}
      {t ? <>Metindeki “{t}”</> : "Metindeki bir sayı"} brief&apos;te, proje bilgisinde, CTA&apos;da ya da ürün / marka
      adında geçmiyor. Metni düzeltin; bilgi doğruysa önce proje bilgisindeki doğrulanmış bilgilere ekleyin.
      {projectId != null && (
        <>
          {" "}
          <Link href={`/projects/${projectId}#project-info`} className="font-medium underline underline-offset-2">
            Proje bilgisini aç
          </Link>
        </>
      )}
      <span className="mt-0.5 block text-[0.92em] opacity-75">Kod: {message}</span>
    </span>
  );
}
