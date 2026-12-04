import { ReactNode } from "react";
import { AlertTriangle, CheckCircle2, Info, XCircle } from "lucide-react";
import { cn } from "@/lib/utils";

const tones = {
  error: { icon: XCircle, className: "bg-danger-soft text-danger" },
  warning: { icon: AlertTriangle, className: "bg-warning-soft text-warning" },
  success: { icon: CheckCircle2, className: "bg-success-soft text-success" },
  info: { icon: Info, className: "bg-primary-soft text-on-primary-soft" },
};

interface AlertProps {
  tone?: keyof typeof tones;
  className?: string;
  children: ReactNode;
}

export default function Alert({ tone = "error", className, children }: AlertProps) {
  const { icon: Icon, className: toneClass } = tones[tone];
  return (
    <div
      role={tone === "error" ? "alert" : "status"}
      className={cn("flex items-start gap-2.5 rounded-lg p-3 text-sm", toneClass, className)}
    >
      <Icon className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
      <div className="min-w-0 [overflow-wrap:anywhere]">{children}</div>
    </div>
  );
}
