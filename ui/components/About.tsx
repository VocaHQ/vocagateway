"use client";

import { useApi } from "../lib/api.ts";
import type { Status } from "../lib/types.ts";
import { Card } from "./ui.tsx";

const REPOSITORY = "https://github.com/VocaHQ/vocagateway";
const FAMILY = [
  ["VocaHQ", "https://vocahq.com"],
  ["VocaLinux", "https://vocalinux.com"],
  ["VocaMac", "https://vocamac.com"],
  ["VocaWin", "https://vocawin.com"],
  ["VocaPhone", "https://vocaphone.vocahq.com"],
  ["VocaGateway", "https://vocagateway.vocahq.com"],
];
const CONTACT = [
  ["Report a bug or idea", `${REPOSITORY}/issues`],
  ["Discord", "https://discord.gg/t6muquAJbm"],
  ["X", "https://x.com/vocahq"],
  ["Email", "mailto:hello@vocahq.com"],
];

function Links({ items }: { items: string[][] }) {
  return (
    <div className="row links">
      {items.map(([label, href]) => <a key={href} href={href} target="_blank" rel="noopener noreferrer">{label}</a>)}
    </div>
  );
}

export function About() {
  const { data } = useApi<Status>("/v1/admin/status");
  return (
    <>
      <section className="card hero">
        <img src="/assets/voca-logo.svg" width="88" height="88" alt="Voca" />
        <div>
          <h1>VocaGateway</h1>
          <p>Speech to text and back, on a machine you own. Recordings you send here leave your device and stay on this machine. There is no Voca account and no Voca cloud.</p>
        </div>
      </section>
      <Card title="This build">
        <dl className="facts">
          <dt>Version</dt><dd>{data?.version ?? "–"}</dd>
          {data?.commit && <><dt>Commit</dt><dd title={data.commit.sha}><code>{data.commit.short_sha}</code></dd></>}
          <dt>Licence</dt><dd><a href={`${REPOSITORY}/blob/main/LICENSE`} target="_blank" rel="noopener noreferrer">AGPL-3.0</a></dd>
        </dl>
      </Card>
      <Card title="Talk to us"><Links items={CONTACT} /></Card>
      <Card title="The Voca family"><Links items={FAMILY} /></Card>
    </>
  );
}
