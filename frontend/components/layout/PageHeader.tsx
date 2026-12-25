import { ReactNode } from "react";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { buttonClass } from "@/components/ui/Button";
import { lastUrl } from "@/lib/searchMemory";

interface PageHeaderProps {
  title: string;
  description?: ReactNode;
  back?: boolean;
  actions?: ReactNode;
}

export default function PageHeader({ title, description, back = false, actions }: PageHeaderProps) {
  return (
    <div className="mb-5 flex flex-wrap items-center gap-3">
      {back && (
        <Link href={lastUrl("/search")} scroll={false} aria-label="Quay lại tìm kiếm" title="Quay lại tìm kiếm" className={buttonClass({ variant: "secondary", size: "icon" })}>
          <ArrowLeft className="size-4" aria-hidden="true" />
        </Link>
      )}
      <div className="min-w-0">
        <h1 className="text-xl font-semibold">{title}</h1>
        {description && <p className="text-sm text-fg-muted [overflow-wrap:anywhere]">{description}</p>}
      </div>
      {actions && <div className="ml-auto flex flex-wrap gap-2">{actions}</div>}
    </div>
  );
}
