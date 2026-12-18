"use client";

// Loads selection.json issue_levels once per page session (GET /settings/selection) for every issue list.

import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { FALLBACK_LEVELS, readIssueLevels, type IssueLevels } from "@/lib/issueLevels";

let cached: Promise<IssueLevels> | null = null;

export function useIssueLevels(): IssueLevels {
  const [lv, setLv] = useState<IssueLevels>(FALLBACK_LEVELS);
  useEffect(() => {
    let alive = true;
    cached ??= api
      .getSettings("selection")
      .then(readIssueLevels)
      .catch(() => {
        cached = null;
        return FALLBACK_LEVELS;
      });
    void cached.then((v) => alive && setLv(v));
    return () => {
      alive = false;
    };
  }, []);
  return lv;
}
