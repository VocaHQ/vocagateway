// The commands shown on the API page. docs/api.md carries the same ones.
export const LANGUAGES = ["curl", "Python", "JavaScript"] as const;
export type Language = (typeof LANGUAGES)[number];

export function example(language: Language, origin: string): string {
  if (language === "curl")
    return `export VOCAGATEWAY_API_KEY="paste your key"

curl ${origin}/v1/audio/transcriptions \\
  -H "Authorization: Bearer $VOCAGATEWAY_API_KEY" \\
  -F file=@recording.mp3 \\
  -F language=en`;
  if (language === "Python")
    return `# pip install openai
import os
from openai import OpenAI

client = OpenAI(
    base_url="${origin}/v1",
    api_key=os.environ["VOCAGATEWAY_API_KEY"],
)
with open("recording.mp3", "rb") as audio:
    result = client.audio.transcriptions.create(
        model="whisper-1",  # required by the library, ignored by the gateway
        file=audio,
    )
print(result.text)`;
  return `// Node.js 20 or later. Save as transcribe.mjs
import { openAsBlob } from "node:fs";

const form = new FormData();
form.set("file", await openAsBlob("recording.mp3"), "recording.mp3");

const response = await fetch("${origin}/v1/audio/transcriptions", {
  method: "POST",
  headers: { Authorization: \`Bearer \${process.env.VOCAGATEWAY_API_KEY}\` },
  body: form,
});
const result = await response.json();
if (!response.ok) throw new Error(result.error.message);
console.log(result.text);`;
}

/** Whether an address only works on the machine the gateway runs on. */
export const isLocal = (host: string) => /^(localhost|127\.|\[?::1)/.test(host);
