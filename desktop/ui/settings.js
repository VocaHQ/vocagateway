import { shell } from "./api.js";
import { action, confirm, h } from "./dom.js";

function row(title, detail, ...controls) {
  return h("li", { class: "row" },
    h("div", { class: "grow" }, h("h3", {}, title), detail && h("p", {}, detail)),
    h("div", { class: "buttons" }, controls));
}

function toggle(title, detail, checked, change) {
  const box = h("input", {
    type: "checkbox", role: "switch", checked, "aria-label": title,
    onchange: action(async () => {
      try {
        await change(box.checked);
      } catch (error) {
        box.checked = !box.checked;
        throw error;
      }
    }),
  });
  return row(title, detail, box);
}

const LINKS = [
  ["Website", "https://vocagateway.vocahq.com"],
  ["Report a problem", "https://github.com/VocaHQ/vocagateway/issues"],
  ["Discord", "https://discord.gg/t6muquAJbm"],
];

const button = (label, run) => h("button", { type: "button", onclick: action(run) }, label);

export function settings(root) {
  const body = h("div", {});
  root.append(h("header", {}, h("h1", {}, "Settings")), body);
  shell("app_state")
    .then((state) => body.replaceChildren(...sections(state)))
    .catch((error) => body.replaceChildren(h("p", { class: "error" }, String(error))));
}

function sections(state) {
  const port = h("input", { type: "number", min: "1024", max: "65535", value: String(state.port), required: true, "aria-label": "Port" });
  const portForm = h("form", {
    class: "buttons",
    onsubmit: (event) => event.preventDefault(),
  }, port, button("Change", async () => {
    if (!port.reportValidity() || Number(port.value) === state.port) return;
    const sure = await confirm({
      title: `Move to port ${port.value}?`,
      detail: "The gateway restarts, and every paired phone must be paired again.",
      act: "Change port",
    });
    if (sure) await shell("set_port", { port: Number(port.value) });
  }));

  const updateResult = h("p", {}, `This is version ${state.version}.`);
  const updateButton = button("Check for updates", async () => {
    const update = await shell("check_updates");
    updateResult.textContent = update.newer
      ? `Version ${update.version} is available. This is version ${state.version}.`
      : `Version ${state.version} is the latest.`;
    if (update.newer) updateButton.replaceWith(button("Open download page", () => shell("open_downloads")));
  });

  return [
    h("h2", {}, "App"),
    h("ul", { class: "rows" },
      toggle("Start at login", "Starts in the background, without opening this window.", state.login,
        (enabled) => shell("set_login", { enabled })),
      toggle("Keep running when the window is closed", "Phones and other apps can go on using it.", state.keep_running,
        (enabled) => shell("set_keep_running", { enabled })),
      h("li", { class: "row" }, h("div", { class: "grow" }, h("h3", {}, "Updates"), updateResult),
        h("div", { class: "buttons" }, updateButton)),
    ),
    h("h2", {}, "Gateway"),
    h("ul", { class: "rows" },
      toggle("Network access", "Lets phones and other computers connect with your access token. Use it only on networks you trust.",
        state.network, (enabled) => shell("set_network", { enabled, view: "settings" })),
      row("Port", "Paired phones must be paired again after a change.", portForm),
      row("Restart", "Stops what is being transcribed.", button("Restart", restart)),
      row("Advanced settings", "Transcript cleanup, processor use, device tokens and diagnostics.",
        button("Open", () => shell("open_admin"))),
    ),
    h("h2", {}, "About"),
    h("section", { class: "panel about" },
      h("img", { src: "logo.svg", width: "64", height: "64", alt: "Voca" }),
      h("div", { class: "grow" },
        h("h3", {}, "VocaGateway"),
        h("p", {}, "Speech to text and back, on this computer. There is no Voca account and no Voca cloud."),
        h("p", { class: "facts" }, LINKS.map(([label, href]) => h("a", { href, target: "_blank", rel: "noopener noreferrer" }, label)))),
    ),
    h("div", { class: "buttons quit" }, button("Quit VocaGateway", () => shell("quit"))),
  ];
}

async function restart() {
  const sure = await confirm({
    title: "Restart the gateway?",
    detail: "Whatever is being transcribed or spoken stops. The log starts again.",
    act: "Restart",
  });
  if (sure) await shell("restart_server", { view: "settings" });
}
