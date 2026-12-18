"use client";

import { Icon } from "./icons";
import { Button, Input } from "./ui";

export interface KeyValueRow {
  key: string;
  value: string;
}

export function rowsFromMapping(mapping: Record<string, string> | null | undefined): KeyValueRow[] {
  return Object.entries(mapping ?? {}).map(([key, value]) => ({ key, value: String(value) }));
}

/** Build a mapping from rows; empty keys are dropped. Returns an error message on duplicate keys. */
export function mappingFromRows(rows: KeyValueRow[]): { mapping: Record<string, string>; error: string | null } {
  const mapping: Record<string, string> = {};
  for (const row of rows) {
    const key = row.key.trim();
    if (!key) continue;
    if (key in mapping) return { mapping, error: `Terim eşlemesinde "${key}" anahtarı birden fazla kez geçiyor.` };
    mapping[key] = row.value.trim();
  }
  return { mapping, error: null };
}

export default function KeyValueEditor({
  rows,
  onChange,
  keyPlaceholder = "anahtar",
  valuePlaceholder = "değer",
}: {
  rows: KeyValueRow[];
  onChange: (rows: KeyValueRow[]) => void;
  keyPlaceholder?: string;
  valuePlaceholder?: string;
}) {
  const update = (i: number, patch: Partial<KeyValueRow>) =>
    onChange(rows.map((r, idx) => (idx === i ? { ...r, ...patch } : r)));

  return (
    <div className="space-y-2">
      {rows.map((row, i) => (
        <div key={i} className="flex items-center gap-2">
          <Input value={row.key} placeholder={keyPlaceholder} onChange={(e) => update(i, { key: e.target.value })} />
          <Icon name="arrowRight" className="h-4 w-4 shrink-0 text-slate-400" />
          <Input value={row.value} placeholder={valuePlaceholder} onChange={(e) => update(i, { value: e.target.value })} />
          <Button
            variant="ghost"
            size="sm"
            icon="trash"
            aria-label="Satırı kaldır"
            title="Satırı kaldır"
            onClick={() => onChange(rows.filter((_, idx) => idx !== i))}
          />
        </div>
      ))}
      <Button variant="secondary" size="sm" icon="plus" onClick={() => onChange([...rows, { key: "", value: "" }])}>
        Satır ekle
      </Button>
    </div>
  );
}
