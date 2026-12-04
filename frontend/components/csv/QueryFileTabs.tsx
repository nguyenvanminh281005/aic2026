import { X } from "lucide-react";
import Card from "@/components/ui/Card";
import { cn } from "@/lib/utils";
import { QueryFile } from "@/types/csv";

interface QueryFileTabsProps {
  files: QueryFile[];
  activeIndex: number;
  onSelect: (index: number) => void;
  onRemove: (index: number) => void;
}

export default function QueryFileTabs({ files, activeIndex, onSelect, onRemove }: QueryFileTabsProps) {
  return (
    <Card className="mb-4 p-3">
      <ul className="flex gap-2 overflow-x-auto p-0.5" aria-label="File truy vấn">
        {files.map((file, index) => {
          const active = index === activeIndex;
          return (
            <li
              key={file.name}
              className={cn(
                "flex shrink-0 items-center rounded-full border text-sm",
                active ? "border-primary bg-primary-soft text-on-primary-soft" : "border-line text-fg-muted",
              )}
            >
              <button type="button" aria-pressed={active} onClick={() => onSelect(index)} className="max-w-48 truncate rounded-l-full py-1 pl-3 pr-1 font-medium">
                {file.name}
              </button>
              <button type="button" onClick={() => onRemove(index)} aria-label={`Xóa ${file.name}`} className="mr-1 flex size-6 items-center justify-center rounded-full hover:bg-danger-soft hover:text-danger">
                <X className="size-3.5" aria-hidden="true" />
              </button>
            </li>
          );
        })}
      </ul>
      <p className="mt-2 max-h-24 overflow-y-auto whitespace-pre-wrap rounded-lg bg-surface-2 p-3 text-sm [overflow-wrap:anywhere]">
        {files[activeIndex]?.content}
      </p>
    </Card>
  );
}
