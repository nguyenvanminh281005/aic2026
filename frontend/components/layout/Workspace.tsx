import { ReactNode } from "react";

/** Sidebar + content. Stacks and scrolls as one page on small screens. */
export default function Workspace({ sidebar, children }: { sidebar: ReactNode; children: ReactNode }) {
  return (
    <div className="grid grid-cols-1 lg:h-full lg:grid-cols-[22rem_minmax(0,1fr)]">
      <aside className="border-b border-line bg-surface p-4 lg:overflow-y-auto lg:border-b-0 lg:border-r">
        {sidebar}
      </aside>
      <section className="min-w-0 p-4 sm:p-6 lg:overflow-y-auto">{children}</section>
    </div>
  );
}
