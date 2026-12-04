import { ArrowDownRight, ArrowUpRight } from "lucide-react";
import Card from "@/components/ui/Card";
import { cn } from "@/lib/utils";
import { Improvement } from "@/types/benchmark";

/** Rounds to `digits` decimals and drops trailing zeros: 7.070 -> "7.07". */
export const formatNumber = (value: number, digits = 3) => String(Number(value.toFixed(digits)));

export default function ImprovementCard({ item }: { item: Improvement }) {
  const { before, after, unit, higher_is_better: higherIsBetter } = item;
  const change = before ? (after - before) / before : null;
  const better = change !== null && (higherIsBetter ? change > 0 : change < 0);
  const Arrow = change !== null && change > 0 ? ArrowUpRight : ArrowDownRight;
  // Unitless values are scores in [0, 1]: fixed decimals so 1 reads as 1.000 next to 0.938.
  const value = (number: number) => (unit ? `${formatNumber(number)} ${unit}` : number.toFixed(3));

  return (
    <Card className="flex flex-col gap-2 p-4">
      <p className="text-xs font-medium uppercase tracking-wide text-fg-muted">{item.area}</p>
      <h3 className="text-sm font-semibold">{item.title}</h3>
      <p className="flex flex-wrap items-baseline gap-x-2 font-mono tabular-nums">
        {before !== null && <span className="text-sm text-fg-muted line-through decoration-1">{value(before)}</span>}
        <span className="text-2xl font-semibold">{value(after)}</span>
        {change !== null && (
          <span
            className={cn(
              "inline-flex items-center gap-0.5 rounded-full px-2 py-0.5 font-sans text-xs font-medium",
              better ? "bg-success-soft text-success" : "bg-danger-soft text-danger",
            )}
          >
            <Arrow className="size-3.5" aria-hidden="true" />
            {better ? "tốt hơn" : "kém hơn"} {Math.abs(change * 100).toFixed(0)}%
          </span>
        )}
      </p>
      <p className="text-sm text-fg-muted">{item.detail}</p>
    </Card>
  );
}
