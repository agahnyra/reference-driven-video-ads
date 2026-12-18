"use client";

import { useState, type KeyboardEvent } from "react";
import { Icon } from "./icons";
import { cx } from "./ui";

/** Free-form tag input: Enter or comma adds a tag, Backspace on empty removes the last one. */
export default function TagsInput({
  value,
  onChange,
  placeholder,
  disabled,
}: {
  value: string[];
  onChange: (tags: string[]) => void;
  placeholder?: string;
  disabled?: boolean;
}) {
  const [draft, setDraft] = useState("");

  const add = (raw: string) => {
    const tags = raw
      .split(",")
      .map((t) => t.trim())
      .filter((t) => t.length > 0 && !value.includes(t));
    if (tags.length > 0) onChange([...value, ...Array.from(new Set(tags))]);
    setDraft("");
  };

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" || e.key === ",") {
      e.preventDefault();
      add(draft);
    } else if (e.key === "Backspace" && draft === "" && value.length > 0) {
      onChange(value.slice(0, -1));
    }
  };

  return (
    <div
      className={cx(
        "flex min-h-[38px] flex-wrap items-center gap-1.5 rounded-lg bg-white px-2 py-1.5 shadow-sm ring-1 ring-inset ring-slate-300",
        "focus-within:ring-2 focus-within:ring-indigo-600",
        disabled && "bg-slate-50 ring-slate-200",
      )}
    >
      {value.map((tag) => (
        <span
          key={tag}
          className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-2 py-0.5 text-xs font-medium text-indigo-700 ring-1 ring-inset ring-indigo-200"
        >
          {tag}
          {!disabled && (
            <button
              type="button"
              aria-label={`${tag} etiketini kaldır`}
              className="rounded text-indigo-400 hover:text-indigo-800"
              onClick={() => onChange(value.filter((t) => t !== tag))}
            >
              <Icon name="x" className="h-3 w-3" />
            </button>
          )}
        </span>
      ))}
      <input
        className="min-w-[8rem] flex-1 border-0 bg-transparent p-0.5 text-sm text-slate-900 outline-none placeholder:text-slate-400 focus:ring-0"
        value={draft}
        disabled={disabled}
        placeholder={value.length === 0 ? placeholder : undefined}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={onKeyDown}
        onBlur={() => draft.trim() && add(draft)}
      />
    </div>
  );
}
