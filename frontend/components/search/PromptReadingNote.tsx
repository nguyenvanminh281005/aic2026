import { PromptReading } from "@/types/search";

interface PromptReadingNoteProps {
  reading: PromptReading;
  /** Runs the search again with this prompt. */
  onSearch: (query: string, asTyped?: boolean) => void;
  typed: string;
}

const linkClass = "font-medium text-primary underline underline-offset-2 hover:no-underline";

/** Tells the user what was actually searched, with a way back when it was read wrong. */
export default function PromptReadingNote({ reading, typed, onSearch }: PromptReadingNoteProps) {
  const { restored, searched, suggestions, translation } = reading;
  if (!restored && suggestions.length === 0 && !translation) return null;

  return (
    <div role="status" className="mb-4 space-y-1 text-sm text-fg-muted [overflow-wrap:anywhere]">
      {restored && (
        <p>
          Đã thêm dấu: <strong className="text-fg">{searched}</strong>.{" "}
          <button type="button" className={linkClass} onClick={() => onSearch(typed, true)}>
            Tìm đúng như đã gõ
          </button>
        </p>
      )}
      {suggestions.length > 0 && (
        <p className="flex flex-wrap gap-x-3 gap-y-1">
          Ý bạn là:
          {suggestions.map((suggestion) => (
            <button key={suggestion} type="button" className={linkClass} onClick={() => onSearch(suggestion)}>
              {suggestion}
            </button>
          ))}
        </p>
      )}
      {translation && <p>Dịch sang tiếng Anh: {translation}</p>}
    </div>
  );
}
