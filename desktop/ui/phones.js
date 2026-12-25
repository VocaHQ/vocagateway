import { gateway, shell } from "./api.js";
import { action, h, notify } from "./dom.js";

const setNetwork = (enabled) => action(() => shell("set_network", { enabled, view: "phones" }));

export function phones(root) {
  const body = h("div", {});
  root.append(h("header", {}, h("h1", {}, "Phones"), h("p", {}, "Dictate on your phone and let this computer do the work.")), body);
  show(body).catch((error) => body.replaceChildren(h("p", { class: "error" }, error.message ?? String(error))));
}

async function show(body) {
  const { network } = await shell("app_state");
  body.replaceChildren(...(network ? await pairing() : offer()));
}

function offer() {
  return [
    h("section", { class: "panel" },
      h("h2", {}, "Phones cannot connect yet"),
      h("p", {}, "VocaGateway only answers this computer. Turn on network access to let phones on your Wi‑Fi or VPN use it. " +
        "They still need the code you will see here. Your system may ask whether to allow connections."),
      h("p", { class: "note" }, "Only do this on a network you trust. Recordings are not encrypted on their way here."),
      h("div", { class: "buttons" },
        h("button", { type: "button", class: "primary", onclick: setNetwork(true) }, "Turn on network access")),
    ),
  ];
}

async function pairing() {
  const code = h("div", { class: "qr", role: "img", "aria-label": "Pairing code" });
  const picker = h("select", { onchange: action(() => draw(picker.value)) });
  let payload = "";

  async function draw(url) {
    const query = url ? `?url=${encodeURIComponent(url)}` : "";
    const [info, svg] = await Promise.all([
      gateway("GET", `/v1/admin/pairing${query}`),
      gateway("GET", `/v1/admin/pairing/qr.svg${query}`),
    ]);
    payload = info.payload;
    code.replaceChildren(h("img", { src: `data:image/svg+xml,${encodeURIComponent(svg)}`, alt: "" }));
    return info;
  }

  const turnOff = h("button", { type: "button", onclick: setNetwork(false) }, "Turn off network access");
  let info;
  try {
    info = await draw();
  } catch (error) {
    // The gateway found no address a phone could reach, and says so.
    return [h("section", { class: "panel" },
      h("h2", {}, "This computer is not on a network"),
      h("p", {}, error.message),
      h("div", { class: "buttons" },
        h("button", { type: "button", class: "primary", onclick: action((event) => show(event.target.closest("main > div"))) }, "Try again"),
        turnOff),
    )];
  }
  const addresses = [...new Set([info.url, ...info.candidates])];
  picker.append(...addresses.map((address) => h("option", { value: address }, address.replace("http://", ""))));

  return [
    h("section", { class: "panel pairing" },
      code,
      h("div", { class: "grow" },
        h("ol", {},
          h("li", {}, "Get VocaPhone at ", h("a", { href: "https://vocaphone.vocahq.com", target: "_blank" }, "vocaphone.vocahq.com"), "."),
          h("li", {}, "Connect the phone to the same network as this computer."),
          h("li", {}, "In the app, open Settings, choose the gateway, and scan this code."),
        ),
        h("label", { class: "field" }, "Address ", picker),
        h("p", { class: "note" }, "If the phone cannot connect, try another address, and check this computer's firewall."),
        h("div", { class: "buttons" },
          h("button", { type: "button", onclick: action(async () => {
            await navigator.clipboard.writeText(payload);
            notify("Copied. It holds your access token, so share it only with your own devices.");
          }) }, "Copy pairing code"),
          turnOff),
      ),
    ),
  ];
}
