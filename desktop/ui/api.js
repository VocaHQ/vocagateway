const TOKEN_KEY = "vocagateway.token";

/** Asks the desktop shell (desktop/src-tauri/src/commands.rs). */
export const shell = (command, args, options) => window.__TAURI__.core.invoke(command, args, options);

export const onShellEvent = (name, handler) =>
  window.__TAURI__.event.listen(name, (event) => handler(event.payload));

/** Asks the gateway, which also served this page. */
export async function gateway(method, path) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: { Authorization: `Bearer ${localStorage.getItem(TOKEN_KEY)}` },
    });
  } catch {
    throw new Error("The gateway did not answer.");
  }
  const isJson = response.headers.get("Content-Type")?.includes("json");
  const body = isJson ? await response.json() : await response.text();
  if (!response.ok) throw new Error(body.error?.message ?? `The gateway answered ${response.status}.`);
  return body;
}
