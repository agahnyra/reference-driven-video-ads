"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState, type FormEvent } from "react";
import { Icon } from "@/components/icons";
import { Button, ErrorBox, Field, Input } from "@/components/ui";
import { errorMessage } from "@/lib/api";
import { useAuth } from "@/lib/auth";

const FLOW = [
  { icon: "file", text: "Brief ve görüntüleri yükleyin" },
  { icon: "sparkles", text: "Model gözlemler, kod puanlar ve kurgu planını çıkarır" },
  { icon: "edit", text: "Storyboard'u onaylayın ya da değiştirin" },
  { icon: "clapper", text: "Formatı seçin, render edin, gerekçeli raporla onaylayın" },
] as const;

export default function LoginPage() {
  const { user, loading, login } = useAuth();
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!loading && user) router.replace("/projects");
  }, [loading, user, router]);

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      await login(email.trim(), password);
      router.replace("/projects");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="grid min-h-full lg:grid-cols-2">
      <div className="hidden flex-col justify-between bg-slate-900 p-12 text-white lg:flex">
        <div className="flex items-center gap-2.5">
          <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-500">
            <Icon name="clapper" className="h-5 w-5" />
          </span>
          <span className="text-base font-semibold">Ad Studio</span>
        </div>
        <div>
          <h2 className="max-w-md text-3xl font-semibold leading-tight tracking-tight">
            Referans odaklı, gerekçeli video reklam üretimi
          </h2>
          <ul className="mt-8 space-y-4">
            {FLOW.map((f, i) => (
              <li key={i} className="flex items-center gap-3 text-sm text-slate-300">
                <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-white/10">
                  <Icon name={f.icon} className="h-4 w-4 text-indigo-300" />
                </span>
                {f.text}
              </li>
            ))}
          </ul>
        </div>
        <p className="text-xs text-slate-500">Boğaziçi Üniversitesi · MIS492 bitirme projesi</p>
      </div>

      <div className="flex items-center justify-center px-4 py-12">
        <div className="w-full max-w-sm">
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Giriş yap</h1>
          <p className="mt-1 text-sm text-slate-500">Panel hesabınızla devam edin.</p>
          <form onSubmit={onSubmit} className="mt-8 space-y-5">
            <Field label="E-posta">
              <Input
                type="email"
                autoComplete="username"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </Field>
            <Field label="Şifre">
              <Input
                type="password"
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            </Field>
            <ErrorBox message={error} />
            <Button type="submit" size="lg" className="w-full" loading={busy}>
              {busy ? "Giriş yapılıyor…" : "Giriş yap"}
            </Button>
          </form>
        </div>
      </div>
    </div>
  );
}
