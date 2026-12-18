"use client";

// App shell navigation (UI redesign §3.1). Groups follow the system structure:
// workspace → active project (overview; "Hazırlık" = set up once: brand kit, media, library, references;
// "Üretim" = per brief: briefs, storyboards, videos) → knowledge base → research → admin.

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Icon, type IconName } from "@/components/icons";
import { cx } from "@/components/ui";
import { useAuth } from "@/lib/auth";
import { ROLE_LABEL } from "@/lib/labels";
import { useWorkspace } from "@/lib/workspace";

interface NavItem {
  href: string;
  label: string;
  icon: IconName;
  /** extra path prefixes that count as this item */
  match?: RegExp;
  exact?: boolean;
  adminOnly?: boolean;
}

function NavLink({ item, active }: { item: NavItem; active: boolean }) {
  return (
    <Link
      href={item.href}
      aria-current={active ? "page" : undefined}
      className={cx(
        "group flex items-center gap-2.5 rounded-lg px-2.5 py-1.5 text-sm transition-colors",
        active ? "bg-indigo-50 font-medium text-indigo-700" : "text-slate-600 hover:bg-slate-100 hover:text-slate-900",
      )}
    >
      <Icon
        name={item.icon}
        className={cx("h-4 w-4 shrink-0", active ? "text-indigo-600" : "text-slate-400 group-hover:text-slate-600")}
      />
      <span className="truncate">{item.label}</span>
    </Link>
  );
}

function Group({ title, children }: { title?: string; children: React.ReactNode }) {
  return (
    <div className="space-y-0.5">
      {title && <div className="px-2.5 pb-1 pt-4 text-[11px] font-semibold uppercase tracking-wider text-slate-400">{title}</div>}
      {children}
    </div>
  );
}

/** A folder inside the project box: small label, items indented under a guide line. */
function SubGroup({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="pt-2">
      <div className="px-2.5 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">{title}</div>
      <div className="ml-3 space-y-0.5 border-l border-slate-200 pl-1.5">{children}</div>
    </div>
  );
}

export default function Sidebar() {
  const pathname = usePathname();
  const { user, isAdmin, logout } = useAuth();
  const { projectId, project } = useWorkspace();

  // Inside /projects/<id>/… the URL is authoritative; on brief/plan/creative/clip/reference pages the page sets the scope.
  const urlProject = pathname.match(/^\/projects\/(\d+)/);
  const scoped = /^\/(briefs|plans|creatives|clips|references)\//.test(pathname);
  const pid = urlProject ? Number(urlProject[1]) : scoped ? projectId : null;

  const isActive = (item: NavItem) => {
    if (item.match?.test(pathname)) return true;
    if (item.exact) return pathname === item.href;
    return pathname === item.href || pathname.startsWith(`${item.href}/`);
  };

  const overviewItem: NavItem | null = pid
    ? { href: `/projects/${pid}`, label: "Genel bakış", icon: "grid", exact: true }
    : null;
  // Set up once, used by every brief.
  const prepNav: NavItem[] = pid
    ? [
        { href: `/projects/${pid}/brand`, label: "Marka kiti", icon: "palette" },
        { href: `/projects/${pid}/media`, label: "Medya", icon: "upload" },
        { href: `/projects/${pid}/library`, label: "Klip kütüphanesi", icon: "film", match: /^\/clips\// },
        { href: `/projects/${pid}/references`, label: "Referanslar", icon: "target", match: /^\/references\// },
      ]
    : [];
  // Made for each brief, in usage order.
  const productionNav: NavItem[] = pid
    ? [
        {
          href: `/projects/${pid}/briefs`,
          label: "Brief'ler",
          icon: "file",
          match: /^\/(briefs\/|projects\/\d+\/briefs)/,
        },
        { href: `/projects/${pid}/plans`, label: "Storyboard'lar", icon: "layers", match: /^\/plans\// },
        { href: `/projects/${pid}/videos`, label: "Videolar", icon: "clapper", match: /^\/creatives\// },
      ]
    : [];

  const projectsItem: NavItem = { href: "/projects", label: "Projeler", icon: "folder", exact: true };

  const knowledge: NavItem[] = [
    { href: "/categories", label: "Kategoriler", icon: "tags" },
    { href: "/profiles", label: "Referans profilleri", icon: "layers" },
  ];
  const research: NavItem[] = [{ href: "/evaluation", label: "Değerlendirme", icon: "beaker" }];
  const admin: NavItem[] = [
    { href: "/settings", label: "Ayarlar ve eşikler", icon: "sliders", match: /^\/settings\/(?!models)/ },
    { href: "/settings/models", label: "AI modelleri", icon: "cpu" },
    { href: "/users", label: "Kullanıcılar", icon: "users", adminOnly: true },
  ];

  const settingsActive = (item: NavItem) =>
    item.href === "/settings" ? pathname === "/settings" || (item.match?.test(pathname) ?? false) : isActive(item);

  return (
    <aside className="sticky top-0 flex print:hidden h-screen w-64 shrink-0 flex-col border-r border-slate-200 bg-white">
      <Link href="/projects" className="flex items-center gap-2.5 px-5 py-4">
        <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white">
          <Icon name="clapper" className="h-4 w-4" />
        </span>
        <span className="leading-tight">
          <span className="block text-sm font-semibold text-slate-900">Ad Studio</span>
          <span className="block text-[11px] text-slate-500">Referans odaklı video reklam</span>
        </span>
      </Link>

      <nav className="flex-1 overflow-y-auto px-3 pb-4">
        <Group>
          <NavLink item={projectsItem} active={isActive(projectsItem)} />
        </Group>

        {pid && (
          <div className="mt-3 rounded-xl bg-slate-50 p-1.5 ring-1 ring-slate-200">
            <div className="flex items-center gap-2 px-2 py-1.5">
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md bg-white text-[11px] font-semibold text-indigo-700 ring-1 ring-slate-200">
                {(project?.name ?? "P").slice(0, 1).toUpperCase()}
              </span>
              <div className="min-w-0">
                <div className="truncate text-sm font-semibold text-slate-900">{project?.name ?? `Proje #${pid}`}</div>
                {project?.category && <div className="truncate text-[11px] text-slate-500">{project.category.name}</div>}
              </div>
            </div>
            <div className="space-y-0.5">
              {overviewItem && <NavLink item={overviewItem} active={isActive(overviewItem)} />}
              <SubGroup title="Hazırlık">
                {prepNav.map((item) => (
                  <NavLink key={item.href} item={item} active={isActive(item)} />
                ))}
              </SubGroup>
              <SubGroup title="Üretim">
                {productionNav.map((item) => (
                  <NavLink key={item.href} item={item} active={isActive(item)} />
                ))}
              </SubGroup>
            </div>
          </div>
        )}

        <Group title="Bilgi tabanı">
          {knowledge.map((item) => (
            <NavLink key={item.href} item={item} active={isActive(item)} />
          ))}
        </Group>
        <Group title="Araştırma">
          {research.map((item) => (
            <NavLink key={item.href} item={item} active={isActive(item)} />
          ))}
        </Group>
        <Group title="Yönetim">
          {admin
            .filter((item) => !item.adminOnly || isAdmin)
            .map((item) => (
              <NavLink key={item.href} item={item} active={settingsActive(item)} />
            ))}
        </Group>
      </nav>

      {user && (
        <div className="flex items-center gap-3 border-t border-slate-200 px-4 py-3">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-100 text-xs font-semibold text-slate-600">
            {user.full_name
              .split(" ")
              .map((s) => s[0])
              .slice(0, 2)
              .join("")
              .toUpperCase()}
          </span>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-medium text-slate-900" title={user.email}>
              {user.full_name}
            </div>
            <div className="text-[11px] text-slate-500">{ROLE_LABEL[user.role] ?? user.role}</div>
          </div>
          <button
            type="button"
            onClick={logout}
            title="Çıkış yap"
            className="rounded-md p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            <Icon name="logout" className="h-4 w-4" />
          </button>
        </div>
      )}
    </aside>
  );
}
