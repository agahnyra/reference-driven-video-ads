"use client";

import { useState, type FormEvent } from "react";
import { useToast } from "@/components/toast";
import {
  Badge,
  Button,
  Card,
  Dialog,
  EmptyState,
  ErrorBox,
  Field,
  Input,
  Loading,
  PageHeader,
  Select,
  Table,
  Td,
  Th,
} from "@/components/ui";
import { api, errorMessage, ROLES, type Role, type User, type UserPatch } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { ROLE_LABEL, label } from "@/lib/labels";
import { formatDate, useLoad } from "@/lib/useLoad";

const ROLE_HINT: Record<Role, string> = {
  admin: "her şey",
  creative: "projeler, brief'ler, medya, planlar",
  media_buyer: "okuma ve aktivasyon",
};

/** UC27 Manage users and roles (admin only). */
export default function UsersPage() {
  const { isAdmin } = useAuth();
  if (!isAdmin) {
    return (
      <div>
        <PageHeader title="Kullanıcılar" />
        <Card>
          <EmptyState
            icon="lock"
            title="Bu sayfa yalnızca yöneticilere açık"
            description="Kullanıcı ve rol yönetimi için yönetici hesabıyla giriş yapın."
          />
        </Card>
      </div>
    );
  }
  return <UsersAdmin />;
}

function UsersAdmin() {
  const { user: me, refresh } = useAuth();
  const toast = useToast();
  const users = useLoad<User[]>(() => api.listUsers());
  const [showForm, setShowForm] = useState(false);
  const [busyId, setBusyId] = useState<number | null>(null);
  const list = users.data ?? [];

  const patch = async (u: User, body: UserPatch) => {
    setBusyId(u.user_id);
    try {
      const updated = await api.updateUser(u.user_id, body);
      users.setData((users.data ?? []).map((x) => (x.user_id === updated.user_id ? updated : x)));
      if (me && updated.user_id === me.user_id) await refresh();
      if (body.role !== undefined) toast.success("Rol güncellendi", `${updated.full_name}: ${label(ROLE_LABEL, updated.role)}`);
      else if (body.is_active !== undefined)
        toast.success(updated.is_active ? "Kullanıcı etkinleştirildi" : "Kullanıcı devre dışı bırakıldı", updated.full_name);
    } catch (err) {
      toast.error("Kullanıcı güncellenemedi", `${u.email}: ${errorMessage(err)}`);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div>
      <PageHeader
        title="Kullanıcılar"
        subtitle={
          <>
            Roller:{" "}
            {ROLES.map((r, i) => (
              <span key={r}>
                {i > 0 && " · "}
                <span className="font-medium text-slate-700">{label(ROLE_LABEL, r)}</span> ({ROLE_HINT[r]})
              </span>
            ))}
          </>
        }
        actions={
          <Button icon="plus" onClick={() => setShowForm(true)}>
            Yeni kullanıcı
          </Button>
        }
      />

      {users.loading && !users.data ? (
        <Loading />
      ) : users.error && !users.data ? (
        <ErrorBox message={users.error} onRetry={() => void users.reload()} />
      ) : list.length === 0 ? (
        <Card>
          <EmptyState icon="users" title="Kullanıcı yok" />
        </Card>
      ) : (
        <>
          <ErrorBox message={users.error} onRetry={() => void users.reload()} />
          <Table>
            <thead>
              <tr>
                <Th className="w-16">No</Th>
                <Th>Ad soyad</Th>
                <Th>E-posta</Th>
                <Th>Rol</Th>
                <Th>Durum</Th>
                <Th>Oluşturulma</Th>
                <Th />
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {list.map((u) => {
                const isMe = me?.user_id === u.user_id;
                const busy = busyId === u.user_id;
                return (
                  <tr key={u.user_id} className={u.is_active ? "hover:bg-slate-50" : "bg-slate-50 text-slate-500"}>
                    <Td className="tabular-nums text-slate-500">{u.user_id}</Td>
                    <Td className="font-medium text-slate-900">
                      {u.full_name}
                      {isMe && (
                        <Badge tone="accent" className="ml-2">
                          Siz
                        </Badge>
                      )}
                    </Td>
                    <Td>{u.email}</Td>
                    <Td>
                      <Select
                        className="w-40 py-1"
                        value={u.role}
                        disabled={busy}
                        onChange={(e) => void patch(u, { role: e.target.value as Role })}
                        aria-label={`${u.full_name} rolü`}
                      >
                        {ROLES.map((r) => (
                          <option key={r} value={r}>
                            {label(ROLE_LABEL, r)}
                          </option>
                        ))}
                      </Select>
                    </Td>
                    <Td>{u.is_active ? <Badge tone="success">Etkin</Badge> : <Badge tone="neutral">Devre dışı</Badge>}</Td>
                    <Td className="whitespace-nowrap text-slate-500">{formatDate(u.created_at)}</Td>
                    <Td className="text-right">
                      <Button
                        size="sm"
                        variant={u.is_active ? "secondary" : "primary"}
                        loading={busy}
                        disabled={isMe && u.is_active}
                        title={isMe && u.is_active ? "Kendi hesabınızı devre dışı bırakamazsınız" : undefined}
                        onClick={() => void patch(u, { is_active: !u.is_active })}
                      >
                        {u.is_active ? "Devre dışı bırak" : "Etkinleştir"}
                      </Button>
                    </Td>
                  </tr>
                );
              })}
            </tbody>
          </Table>
        </>
      )}

      <CreateUserDialog
        key={showForm ? "open" : "closed"}
        open={showForm}
        onClose={() => setShowForm(false)}
        onCreated={(u) => {
          toast.success("Kullanıcı oluşturuldu", `${u.full_name} · ${label(ROLE_LABEL, u.role)}`);
          setShowForm(false);
          void users.reload();
        }}
      />
    </div>
  );
}

function CreateUserDialog({
  open,
  onClose,
  onCreated,
}: {
  open: boolean;
  onClose: () => void;
  onCreated: (u: User) => void;
}) {
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [role, setRole] = useState<Role>("creative");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!fullName.trim() || !email.trim() || !password) return setError("Tüm alanlar zorunludur.");
    setSaving(true);
    try {
      onCreated(await api.createUser({ full_name: fullName.trim(), email: email.trim(), role, password }));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Yeni kullanıcı"
      description="Kullanıcı ilk girişte bu parolayı kullanır; parola hiçbir ekranda gösterilmez."
    >
      <form onSubmit={submit} className="space-y-4" autoComplete="off">
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Ad soyad" required>
            <Input value={fullName} onChange={(e) => setFullName(e.target.value)} autoFocus />
          </Field>
          <Field label="E-posta" required>
            <Input type="email" value={email} onChange={(e) => setEmail(e.target.value)} />
          </Field>
          <Field label="Rol" required hint={ROLE_HINT[role]}>
            <Select value={role} onChange={(e) => setRole(e.target.value as Role)}>
              {ROLES.map((r) => (
                <option key={r} value={r}>
                  {label(ROLE_LABEL, r)}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="İlk parola" required>
            <Input
              type="password"
              autoComplete="new-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </Field>
        </div>
        <ErrorBox message={error} />
        <div className="flex justify-end gap-2 pt-2">
          <Button variant="secondary" onClick={onClose} disabled={saving}>
            Vazgeç
          </Button>
          <Button type="submit" loading={saving}>
            Kullanıcı oluştur
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
