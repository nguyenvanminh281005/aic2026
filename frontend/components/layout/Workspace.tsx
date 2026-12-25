"use client";

import { ReactNode, useState } from "react";
import { ChevronDown, Search } from "lucide-react";
import { cn } from "@/lib/utils";

interface WorkspaceProps {
  sidebar: ReactNode;
  /** The current search in one line: stands for the form on small screens. */
  summary: string;
  /** Changes with every search, which folds the form again. */
  searchKey: string;
  children: ReactNode;
}

/** Sidebar + content. Stacks and scrolls as one page on small screens, with the form folded away. */
export default function Workspace({ sidebar, summary, searchKey, children }: WorkspaceProps) {
  const [openFor, setOpenFor] = useState<string | null>(null);
  const open = openFor === searchKey;

  return (
    <div className="grid grid-cols-1 lg:h-full lg:grid-cols-[22rem_minmax(0,1fr)]">
      <aside className="border-b border-line bg-surface px-4 py-2 lg:overflow-y-auto lg:border-b-0 lg:border-r lg:py-4">
        <button
          type="button"
          aria-expanded={open}
          aria-controls="search-form"
          onClick={() => setOpenFor(open ? null : searchKey)}
          className="flex min-h-11 w-full items-center gap-2 text-left text-sm lg:hidden"
        >
          <Search className="size-4 shrink-0 text-fg-muted" aria-hidden="true" />
          <span className="min-w-0 flex-1 truncate font-medium">{summary}</span>
          <span className="shrink-0 text-primary">{open ? "Thu gọn" : "Sửa"}</span>
          <ChevronDown className={cn("size-4 shrink-0 transition-transform", open && "rotate-180")} aria-hidden="true" />
        </button>
        <div id="search-form" className={cn("py-2 lg:block lg:py-0", !open && "hidden")}>
          {sidebar}
        </div>
      </aside>
      <section data-scroll="content" className="min-w-0 p-4 sm:p-6 lg:overflow-y-auto">
        {children}
      </section>
    </div>
  );
}
