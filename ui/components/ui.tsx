"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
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
  const notify = useCallback<Notify>((message, failed = false) => {
    clearTimeout(timer.current);
    setToast({ message, failed });
    timer.current = setTimeout(() => setToast(null), 5000);
  }, []);
  return (
    <ToastContext value={notify}>
      {children}
      <div className="toast-region" role="status" aria-live="polite">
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

export function Dialog(props: { title: string; onClose: () => void; children: ReactNode }) {
  const element = useRef<HTMLDialogElement>(null);
  useEffect(() => element.current?.showModal(), []);
  return (
    <dialog
      ref={element}
      aria-label={props.title}
      onClose={props.onClose}
      onClick={(event) => event.target === element.current && element.current?.close()}
    >
      <div className="dialog-body">
        <div className="card-head">
          <h2>{props.title}</h2>
          <button type="button" className="quiet" onClick={() => element.current?.close()}>
            Close
          </button>
        </div>
        {props.children}
      </div>
    </dialog>
  );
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
