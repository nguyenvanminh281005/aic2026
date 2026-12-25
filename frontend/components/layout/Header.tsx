"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { FileSpreadsheet, Gauge, ListOrdered, Search, Target } from "lucide-react";
import { lastUrl } from "@/lib/searchMemory";
import { cn } from "@/lib/utils";

const navigation = [
  { href: "/search", label: "Tìm kiếm", icon: Search },
  { href: "/trake", label: "TRAKE", icon: ListOrdered },
  { href: "/create-csv", label: "Tạo CSV", icon: FileSpreadsheet },
  { href: "/benchmark", label: "Benchmark", icon: Gauge },
];

export default function Header() {
  const pathname = usePathname();

  return (
    <header className="h-14 shrink-0 border-b border-line bg-surface">
      <div className="flex h-full items-center justify-between gap-4 px-4 sm:px-6">
        <Link href="/search" className="flex items-center gap-2.5 rounded-md">
          <span className="flex size-8 items-center justify-center rounded-lg bg-primary text-on-primary">
            <Target className="size-5" aria-hidden="true" />
          </span>
          <span className="hidden text-base font-semibold sm:inline">Peakleball</span>
        </Link>

        <nav className="flex items-center gap-1" aria-label="Điều hướng chính">
          {navigation.map(({ href, label, icon: Icon }) => {
            const active = pathname === href;
            return (
              <Link
                key={href}
                // From another page, back to the last search; on the page itself, a fresh start.
                href={active ? href : lastUrl(href)}
                scroll={false}
                aria-current={active ? "page" : undefined}
                aria-label={label}
                title={label}
                className={cn(
                  "flex h-10 min-w-10 items-center justify-center gap-2 rounded-md px-3 text-sm font-medium transition-colors",
                  active
                    ? "bg-primary-soft text-on-primary-soft"
                    : "text-fg-muted hover:bg-surface-2 hover:text-fg",
                )}
              >
                <Icon className="size-4" aria-hidden="true" />
                <span className="hidden md:inline">{label}</span>
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
