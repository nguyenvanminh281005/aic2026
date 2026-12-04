"use client";

import { ReactNode, useEffect, useId, useRef } from "react";
import { X } from "lucide-react";
import Button from "./Button";

interface ModalProps {
  onClose: () => void;
  title: string;
  children: ReactNode;
}

/** Built on <dialog>, which provides the focus trap, Escape to close and focus restore. */
export default function Modal({ onClose, title, children }: ModalProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const bodyRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const dialog = ref.current;
    if (dialog && !dialog.open) dialog.showModal();
    // Focus the content so keyboard shortcuts apply to it rather than to the close button.
    bodyRef.current?.focus();
    return () => dialog?.close();
  }, []);

  return (
    <dialog
      ref={ref}
      aria-labelledby={titleId}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
      className="m-auto w-[min(56rem,calc(100vw-1.5rem))] max-h-[92dvh] rounded-xl border border-line bg-surface p-0 text-fg shadow-2xl backdrop:bg-black/70"
    >
      <div className="flex items-center justify-between gap-3 border-b border-line py-2 pl-4 pr-2">
        <h2 id={titleId} className="min-w-0 truncate text-base font-semibold">
          {title}
        </h2>
        <Button variant="ghost" size="icon" onClick={onClose} aria-label="Đóng">
          <X className="size-5" aria-hidden="true" />
        </Button>
      </div>
      <div ref={bodyRef} tabIndex={-1} className="p-4 outline-none">
        {children}
      </div>
    </dialog>
  );
}
