import { ReactNode } from "react";
import { LucideIcon } from "lucide-react";
import Card from "@/components/ui/Card";

interface HeroProps {
  icon: LucideIcon;
  title: string;
  subtitle: string;
  children: ReactNode;
  /** Shown under the form. */
  footer?: ReactNode;
}

/** Centered starting screen shown before the first search. */
export default function Hero({ icon: Icon, title, subtitle, children, footer }: HeroProps) {
  return (
    <div className="mx-auto flex min-h-full w-full max-w-3xl flex-col justify-center px-4 py-8">
      <div className="mb-6 text-center">
        <span className="mb-3 inline-flex size-12 items-center justify-center rounded-xl bg-primary-soft text-on-primary-soft">
          <Icon className="size-6" aria-hidden="true" />
        </span>
        <h1 className="text-balance text-2xl font-semibold sm:text-3xl">{title}</h1>
        <p className="mt-2 text-balance text-fg-muted">{subtitle}</p>
      </div>
      <Card className="p-5 sm:p-6">{children}</Card>
      {footer}
    </div>
  );
}
