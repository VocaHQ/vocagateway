const TOKEN_KEY = "vocagateway.token";

/** Asks the desktop shell (desktop/src-tauri/src/commands.rs). */
export const shell = (command, args, options) => window.__TAURI__.core.invoke(command, args, options);

export const onShellEvent = (name, handler) =>
  window.__TAURI__.event.listen(name, (event) => handler(event.payload));

/** Asks the gateway, which also served this page. Throws what it says is wrong. */
export async function request(method, path, { body, signal } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method,
      signal,
      headers: {
        Authorization: `Bearer ${localStorage.getItem(TOKEN_KEY)}`,
        ...(body && { "Content-Type": "application/json" }),
      },
      body: body && JSON.stringify(body),
    });
  } catch {
    throw new Error("The gateway did not answer.");
  }
  if (response.ok) return response;
  const problem = isJson(response) ? await response.json() : {};
  throw new Error(problem.error?.message ?? `The gateway answered ${response.status}.`);
}

const isJson = (response) => response.headers.get("Content-Type")?.includes("json");

export async function gateway(method, path, body) {
  const response = await request(method, path, { body });
  return isJson(response) ? response.json() : response.text();
}
