"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
  type ReactNode,
} from "react";

import type { Piece } from "../lib/diff.ts";
import type { Transfer } from "../lib/types.ts";
import { bytes } from "../lib/format.ts";

type Notify = (message: string, failed?: boolean) => void;
const ToastContext = createContext<Notify>(() => {});
export const useToast = () => useContext(ToastContext);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toast, setToast] = useState<{ message: string; failed: boolean } | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const region = useRef<HTMLDivElement>(null);
  const notify = useCallback<Notify>((message, failed = false) => {
    clearTimeout(timer.current);
    setToast({ message, failed });
    // Shown again each time, which puts it above a dialog opened since.
    region.current?.hidePopover?.();
    region.current?.showPopover?.();
    timer.current = setTimeout(() => setToast(null), 5000);
  }, []);
  return (
    <ToastContext value={notify}>
      {children}
      <div ref={region} popover="manual" className="toast-region" role="status" aria-live="polite">
        {toast && <div className={toast.failed ? "toast failed" : "toast"}>{toast.message}</div>}
      </div>
    </ToastContext>
  );
}

/** Runs an action, disables its button meanwhile, and reports a failure. */
export function useAction() {
  const notify = useToast();
  const [busy, setBusy] = useState(false);
  const run = useCallback(
    async (action: () => Promise<unknown>, done?: string) => {
      setBusy(true);
      try {
        await action();
        if (done) notify(done);
      } catch (problem) {
        notify((problem as Error).message, true);
      } finally {
        setBusy(false);
      }
    },
    [notify],
  );
  return { busy, run };
}

export function PageHead({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="page-head">
      <h1>{title}</h1>
      {children && <p>{children}</p>}
    </header>
  );
}

export function Card(props: { title?: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section className="card">
      {(props.title || props.aside) && (
        <div className="card-head">
          {props.title && <h2>{props.title}</h2>}
          {props.aside}
        </div>
      )}
      {props.children}
    </section>
  );
}

export function Loading({ error }: { error?: string }) {
  if (error) return <p className="notice failed">{error}</p>;
  return (
    <div className="skeletons" aria-label="Loading">
      <div className="skeleton" />
      <div className="skeleton" />
      <div className="skeleton" />
    </div>
  );
}

export function Field(props: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="field">
      <span>{props.label}</span>
      {props.children}
      {props.hint && <small>{props.hint}</small>}
    </label>
  );
}

export function Switch(props: {
  label: string;
  hint?: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className="switch-row">
      <span>
        {props.label}
        {props.hint && <small>{props.hint}</small>}
      </span>
      <input
        type="checkbox"
        role="switch"
        checked={props.checked}
        disabled={props.disabled}
        onChange={(event) => props.onChange(event.target.checked)}
      />
    </label>
  );
}

export function Chip(props: { on: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <button type="button" className="chip" aria-pressed={props.on} onClick={props.onClick}>
      {props.children}
    </button>
  );
}

export function Progress({ transfer }: { transfer: Transfer }) {
  const ratio = Math.min(1, Math.max(0, transfer.progress ?? 0));
  const percent = Math.round(ratio * 100);
  return (
    <div className="progress-block">
      <div
        className="progress"
        role="progressbar"
        aria-label="Download"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
      >
        <span style={{ transform: `scaleX(${ratio})` }} />
      </div>
      <small>
        {percent}% · {bytes(transfer.downloaded_bytes ?? 0)} of {bytes(transfer.total_bytes ?? 0)}
      </small>
    </div>
  );
}

export function Changes({ pieces }: { pieces: Piece[] }) {
  return pieces.map((piece, index) =>
    piece.changed ? <mark key={index}>{piece.text}</mark> : <span key={index}>{piece.text}</span>,
  );
}

/**
 * A dialog over the page. `actions` stay in view below what scrolls. With `keep`,
 * a click beside it does not close it: for what is shown only once.
 */
export function Dialog(props: {
  title: string;
  onClose: () => void;
  children: ReactNode;
  actions?: ReactNode;
  keep?: boolean;
}) {
  const element = useRef<HTMLDialogElement>(null);
  const title = useId();
  useEffect(() => {
    element.current?.showModal();
    // The browser would choose the Close button.
    element.current?.querySelector<HTMLElement>("input, .dialog-actions button")?.focus();
  }, []);
  return (
    <dialog
      ref={element}
      aria-labelledby={title}
      onClose={props.onClose}
      onClick={(event) => !props.keep && event.target === element.current && element.current?.close()}
    >
      <div className="dialog-frame">
        <header className="dialog-head">
          <h2 id={title}>{props.title}</h2>
          <button type="button" className="quiet icon" aria-label="Close" onClick={() => element.current?.close()}>
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" /></svg>
          </button>
        </header>
        <div className="dialog-body">{props.children}</div>
        {props.actions && <footer className="dialog-actions">{props.actions}</footer>}
      </div>
    </dialog>
  );
}

interface Question {
  title: string;
  detail: string;
  /** What the button does, such as "Delete". */
  action: string;
}
const ConfirmContext = createContext<(question: Question) => Promise<boolean>>(async () => false);
/** Asks before something that cannot be undone. Always `await` the answer. */
export const useConfirm = () => useContext(ConfirmContext);

export function ConfirmProvider({ children }: { children: ReactNode }) {
  const element = useRef<HTMLDialogElement>(null);
  const answer = useRef<(yes: boolean) => void>(() => {});
  const [question, setQuestion] = useState<Question | null>(null);
  const ask = useCallback((next: Question) => new Promise<boolean>((resolve) => {
    answer.current(false);
    answer.current = resolve;
    setQuestion(next);
    const dialog = element.current!;
    dialog.returnValue = "";
    if (!dialog.open) dialog.showModal();
  }), []);
  return (
    <ConfirmContext value={ask}>
      {children}
      <dialog
        ref={element}
        className="confirm"
        role="alertdialog"
        aria-labelledby="confirm-title"
        aria-describedby="confirm-detail"
        onClose={() => answer.current(element.current?.returnValue === "yes")}
        onClick={(event) => event.target === element.current && element.current?.close()}
      >
        <form method="dialog" className="dialog-frame">
          <div className="dialog-body">
            <h2 id="confirm-title">{question?.title}</h2>
            <p id="confirm-detail">{question?.detail}</p>
          </div>
          <footer className="dialog-actions">
            {/* First, so that Enter on a dialog nobody read changes nothing. */}
            <button value="" autoFocus>Cancel</button>
            <button value="yes" className="danger">{question?.action}</button>
          </footer>
        </form>
      </dialog>
    </ConfirmContext>
  );
}

export function saveFile(content: Blob, name: string): void {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(content);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
}

export async function copyText(text: string): Promise<void> {
  // The clipboard API needs HTTPS or localhost; a gateway is often plain HTTP on a LAN.
  if (navigator.clipboard) return navigator.clipboard.writeText(text);
  const area = document.createElement("textarea");
  area.value = text;
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.append(area);
  area.select();
  const copied = document.execCommand("copy");
  area.remove();
  if (!copied) throw new Error("Could not copy. Select the text and copy it yourself.");
}
