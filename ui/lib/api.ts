"use client";

import { useCallback, useEffect, useRef, useState } from "react";

// The desktop shell stores the token under the same key, to sign in by itself.
const TOKEN_KEY = "vocagateway.token";
export const MINIMUM_TOKEN_LENGTH = 32;

const cache = new Map<string, unknown>();
let onRejected: (message: string) => void = () => {};

export const token = {
  get: () => localStorage.getItem(TOKEN_KEY) ?? "",
  set: (value: string) => localStorage.setItem(TOKEN_KEY, value),
  clear: () => {
    localStorage.removeItem(TOKEN_KEY);
    cache.clear();
  },
  whenRejected: (handler: (message: string) => void) => {
    onRejected = handler;
  },
};

export async function request(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token.get()}`);
  const response = await fetch(path, { ...init, headers, cache: "no-store" });
  if (response.ok) return response;
  if (response.status === 401) {
    token.clear();
    onRejected("The gateway did not accept that token. Paste the current one.");
  }
  const body = await response.json().catch(() => null);
  throw new Error(body?.error?.message ?? `The gateway answered with error ${response.status}.`);
}

export async function api<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const response = await request(path, {
    method,
    ...(body === undefined
      ? {}
      : { body: JSON.stringify(body), headers: { "Content-Type": "application/json" } }),
  });
  return response.json();
}

/**
 * Read an endpoint, showing the last answer at once while a new one loads.
 * With `every`, reads it again on that interval while the page is visible.
 */
export function useApi<T>(path: string | null, every?: number) {
  const [data, setData] = useState<T | undefined>(() =>
    path ? (cache.get(path) as T | undefined) : undefined,
  );
  const [error, setError] = useState("");
  const latest = useRef(0);

  const reload = useCallback(async () => {
    if (!path) return;
    const turn = ++latest.current;
    try {
      const next = await api<T>(path);
      cache.set(path, next);
      // A slow answer must not replace a newer one.
      if (turn === latest.current) {
        setData(next);
        setError("");
      }
    } catch (problem) {
      if (turn === latest.current) setError((problem as Error).message);
    }
  }, [path]);

  useEffect(() => {
    setData(path ? (cache.get(path) as T | undefined) : undefined);
    void reload();
    return () => {
      latest.current += 1;
    };
  }, [path, reload]);

  useEffect(() => {
    if (!every) return;
    const refresh = () => {
      if (!document.hidden) void reload();
    };
    const timer = setInterval(refresh, every);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [every, reload]);

  return { data, error, reload };
}
