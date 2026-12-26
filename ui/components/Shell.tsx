"use client";

import { startTransition, useCallback, useEffect, useState, type ReactNode } from "react";

import { MINIMUM_TOKEN_LENGTH, token, useApi } from "../lib/api.ts";
import { engineLabel } from "../lib/format.ts";
import type { Status } from "../lib/types.ts";
import { About } from "./About.tsx";
import { Api } from "./Api.tsx";
import { Cleanup } from "./Cleanup.tsx";
import { Logs } from "./Logs.tsx";
import { Models } from "./Models.tsx";
import { Overview } from "./Overview.tsx";
import { Pair } from "./Pair.tsx";
import { Settings } from "./Settings.tsx";
import { ConfirmProvider, Loading, ToastProvider } from "./ui.tsx";
import { Voices } from "./Voices.tsx";

export type Go = (page: string) => void;

const PAGES: Record<string, { label: string; icon: string; view: (go: Go, status: Status) => ReactNode }> = {
  overview: { label: "Overview", icon: "M3 10l9-7 9 7v10H3zM9 20v-7h6v7", view: (go, status) => <Overview go={go} status={status} /> },
  models: { label: "Models", icon: "M4 4h16v6H4zM4 14h16v6H4z", view: () => <Models /> },
  cleanup: { label: "Cleanup", icon: "M4 7h16M4 12h10M4 17h7M17 14l1.5 3L22 18.5l-3.5 1.5L17 23l-1.5-3L12 18.5l3.5-1.5z", view: () => <Cleanup /> },
  voices: { label: "Voices", icon: "M4 9v6h4l5 4V5L8 9zM16 9a4 4 0 0 1 0 6M18.5 6.5a8 8 0 0 1 0 11", view: (go) => <Voices go={go} /> },
  pair: { label: "Pair & test", icon: "M8 2h8v20H8zM11 18h2", view: () => <Pair /> },
  api: { label: "API", icon: "M8 7l-5 5 5 5M16 7l5 5-5 5M13.5 4l-3 16", view: (go) => <Api go={go} /> },
  logs: { label: "Logs", icon: "M5 3h14v18H5zM9 8h6M9 12h6M9 16h3", view: () => <Logs /> },
  settings: { label: "Settings", icon: "M4 6h16M4 12h16M4 18h16M8 3v6M16 9v6M10 15v6", view: () => <Settings /> },
  about: { label: "About", icon: "M12 11v6M12 7h.01M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0", view: () => <About /> },
};
const MENU: [string, string[]][] = [
  ["", ["overview"]],
  ["Speech", ["models", "cleanup", "voices"]],
  ["Connect", ["pair", "api"]],
  ["Gateway", ["logs", "settings", "about"]],
];

function pageFromAddress(): string {
  const name = location.hash.slice(1);
  if (name === "test") return "pair";
  return name in PAGES ? name : "overview";
}

export function Shell() {
  // The token and the page live in the browser, so the exported HTML has neither.
  const [ready, setReady] = useState(false);
  const [signedIn, setSignedIn] = useState(false);
  const [refusal, setRefusal] = useState("");

  useEffect(() => {
    token.whenRejected((message) => {
      setRefusal(message);
      setSignedIn(false);
    });
    setSignedIn(token.get().length >= MINIMUM_TOKEN_LENGTH);
    setReady(true);
  }, []);

  if (!ready) return <div className="boot" />;
  return (
    <ToastProvider>
      {signedIn ? (
        <ConfirmProvider><Workspace /></ConfirmProvider>
      ) : (
        <SignIn
          refusal={refusal}
          onDone={() => {
            setRefusal("");
            setSignedIn(true);
          }}
        />
      )}
    </ToastProvider>
  );
}

function SignIn({ refusal, onDone }: { refusal: string; onDone: () => void }) {
  const [error, setError] = useState(refusal);
  return (
    <main className="sign-in">
      <form
        className="card"
        action={(form) => {
          const value = String(form.get("token")).trim();
          if (value.length < MINIMUM_TOKEN_LENGTH) {
            setError(`A gateway token has at least ${MINIMUM_TOKEN_LENGTH} characters.`);
            return;
          }
          token.set(value);
          onDone();
        }}
      >
        <img src="/assets/voca-logo.svg" width="56" height="56" alt="" />
        <h1>Connect to your gateway</h1>
        <p>Paste the gateway token. It stays in this browser. To see it, run this on the gateway:</p>
        <code className="block">cat ~/.config/vocagateway/token</code>
        <label className="field">
          <span>Gateway token</span>
          <input name="token" type="password" autoComplete="off" spellCheck={false} autoFocus />
        </label>
        {error && <p className="notice failed" role="alert">{error}</p>}
        <button className="primary">Connect</button>
      </form>
    </main>
  );
}

function Workspace() {
  const [page, setPage] = useState(pageFromAddress);
  // The one place that reads the status; the Overview shows this same answer.
  const { data: status, error } = useApi<Status>("/v1/admin/status", page === "overview" ? 2000 : 5000);

  const go = useCallback<Go>((name) => {
    history.pushState(null, "", `#${name}`);
    startTransition(() => setPage(name));
    scrollTo(0, 0);
  }, []);

  useEffect(() => {
    const follow = () => setPage(pageFromAddress());
    addEventListener("popstate", follow);
    addEventListener("hashchange", follow);
    return () => {
      removeEventListener("popstate", follow);
      removeEventListener("hashchange", follow);
    };
  }, []);

  // On a phone the menu scrolls sideways, and the current page may be out of view.
  useEffect(() => {
    document.querySelector(".rail [aria-current]")?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [page]);

  const lost = Boolean(status && error);
  const ready = status?.engine.ready && !lost;
  return (
    <div className="layout">
      <a className="skip" href="#content" onClick={(event) => {
        event.preventDefault();
        document.getElementById("content")?.focus();
      }}>
        Skip to content
      </a>
      <aside className="rail">
        <div className="brand">
          <img src="/assets/voca-logo.svg" width="34" height="34" alt="" />
          <strong>VocaGateway</strong>
        </div>
        <nav aria-label="Gateway">
          {MENU.map(([group, names]) => (
            <div key={group} className="menu-group">
              {group && <p>{group}</p>}
              {names.map((name) => (
                <a
                  key={name}
                  href={`#${name}`}
                  aria-current={page === name ? "page" : undefined}
                  onClick={(event) => {
                    event.preventDefault();
                    go(name);
                  }}
                >
                  <svg viewBox="0 0 24 24" aria-hidden="true"><path d={PAGES[name]!.icon} /></svg>
                  <span>{PAGES[name]!.label}</span>
                </a>
              ))}
            </div>
          ))}
        </nav>
        <button type="button" className="engine" onClick={() => go("models")}>
          <span className={ready ? "dot on" : "dot"} aria-hidden="true" />
          <span>
            <strong>{!status ? "Connecting" : lost ? "Reconnecting" : ready ? "Ready" : "Not ready"}</strong>
            <small>{status ? engineLabel(status.engine.name) : " "}</small>
          </span>
        </button>
        <ThemeSwitch />
      </aside>
      <main id="content" tabIndex={-1}>
        {lost && (
          <p className="notice failed" role="alert">
            The gateway is not answering. What you see is from the last answer; this page keeps trying.
          </p>
        )}
        {status && <ExposureNotice host={status.bind_host} />}
        <div className="page" key={page}>
          {page === "overview" && !status ? <Loading error={error} /> : PAGES[page]!.view(go, status!)}
        </div>
      </main>
    </div>
  );
}

const THEMES = [
  ["system", "Same as this device", "M4 5h16v11H4zM9 20h6M12 16v4"],
  ["light", "Light", "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6l1.5 1.5M16.9 16.9l1.5 1.5M5.6 18.4l1.5-1.5M16.9 7.1l1.5-1.5"],
  ["dark", "Dark", "M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z"],
] as const;
const THEME_KEY = "vocagateway.theme";

function ThemeSwitch() {
  const [theme, setTheme] = useState<string>(() => localStorage.getItem(THEME_KEY) ?? "system");
  useEffect(() => {
    const media = matchMedia("(prefers-color-scheme: dark)");
    const apply = () => {
      const dark = theme === "dark" || (theme === "system" && media.matches);
      document.documentElement.dataset.theme = dark ? "dark" : "light";
    };
    apply();
    media.addEventListener("change", apply);
    return () => media.removeEventListener("change", apply);
  }, [theme]);
  return (
    <div className="theme" role="group" aria-label="Theme">
      {THEMES.map(([name, label, icon]) => (
        <button
          key={name}
          type="button"
          aria-label={label}
          title={label}
          aria-pressed={theme === name}
          onClick={() => {
            localStorage.setItem(THEME_KEY, name);
            setTheme(name);
          }}
        >
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d={icon} /></svg>
        </button>
      ))}
    </div>
  );
}

const DISMISS_KEY = "vocagateway.exposure-dismiss-until";
const DAY = 24 * 60 * 60 * 1000;

function ExposureNotice({ host }: { host: string }) {
  const [hidden, setHidden] = useState(() => Number(localStorage.getItem(DISMISS_KEY)) > Date.now());
  if (hidden || !["0.0.0.0", "::", ""].includes(host)) return null;
  return (
    <div className="notice warn">
      <p>
        <strong>Listening on every network interface.</strong> The API still needs the token. Keep
        the firewall on, use Tailscale for remote access, and never publish this port to the
        internet.
      </p>
      <button
        type="button"
        className="quiet"
        onClick={() => {
          localStorage.setItem(DISMISS_KEY, String(Date.now() + DAY));
          setHidden(true);
        }}
      >
        Hide for a day
      </button>
    </div>
  );
}
