"use client";

// Project scope for the app shell (UI redesign §3.1): pages inside a project (and its briefs, plans, creatives,
// clips, references) tell the sidebar which project is active, so the project navigation stays visible.

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { api, type Project } from "./api";

interface WorkspaceState {
  projectId: number | null;
  project: Project | null;
  setProjectId: (id: number | null) => void;
}

const WorkspaceContext = createContext<WorkspaceState>({
  projectId: null,
  project: null,
  setProjectId: () => undefined,
});

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [projectId, setProjectId] = useState<number | null>(null);
  const [project, setProject] = useState<Project | null>(null);

  useEffect(() => {
    if (!projectId) {
      setProject(null);
      return;
    }
    if (project?.project_id === projectId) return;
    let cancelled = false;
    api
      .getProject(projectId)
      .then((p) => !cancelled && setProject(p))
      .catch(() => !cancelled && setProject(null));
    return () => {
      cancelled = true;
    };
  }, [projectId, project?.project_id]);

  return <WorkspaceContext.Provider value={{ projectId, project, setProjectId }}>{children}</WorkspaceContext.Provider>;
}

export function useWorkspace(): WorkspaceState {
  return useContext(WorkspaceContext);
}

/** Declare the active project for the shell; pass null/undefined while it is still unknown. */
export function useProjectScope(projectId: number | null | undefined): Project | null {
  const { setProjectId, project } = useWorkspace();
  useEffect(() => {
    if (projectId) setProjectId(projectId);
  }, [projectId, setProjectId]);
  return project && project.project_id === projectId ? project : null;
}
