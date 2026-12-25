/* eslint-disable @next/next/no-img-element -- keyframes served by the retrieval backend */
"use client";

import Card from "@/components/ui/Card";
import { ExamplePrompt, mediaUrl } from "@/lib/api";

interface ExamplePromptsProps {
  examples: ExamplePrompt[];
  onSearch: (query: string) => void;
}

export default function ExamplePrompts({ examples, onSearch }: ExamplePromptsProps) {
  if (examples.length === 0) return null;
  return (
    <section aria-labelledby="examples" className="mt-6">
      <h2 id="examples" className="mb-3 text-sm font-medium text-fg-muted">
        Hoặc thử một câu có sẵn
      </h2>
      <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3">
        {examples.map(({ label, query, image_url }) => (
          <li key={query}>
            <Card className="h-full overflow-hidden transition-colors hover:border-primary">
              <button type="button" onClick={() => onSearch(query)} className="flex h-full w-full cursor-pointer flex-col text-left">
                <img src={mediaUrl(image_url)} alt="" className="aspect-video w-full object-cover" />
                <span className="p-2.5 text-sm">
                  <span className="block text-xs text-fg-muted">{label}</span>
                  {query}
                </span>
              </button>
            </Card>
          </li>
        ))}
      </ul>
    </section>
  );
}
