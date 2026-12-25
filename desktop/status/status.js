const { invoke } = window.__TAURI__.core;
const POLL_MS = 400;
const element = (id) => document.getElementById(id);

const TITLES = {
  port_in_use: "Another program is using the port",
  stopped: "VocaGateway stopped",
};

function describe(status) {
  if (status.state === "stopping") return ["Stopping VocaGateway", "Finishing what is in progress."];
  if (status.state !== "failed") {
    return ["Starting VocaGateway", "The first start can take a minute."];
  }
  const title = TITLES[status.code] ?? "VocaGateway could not start";
  if (status.code !== "port_in_use") return [title, status.message];
  return [
    title,
    `${status.message} It may be another VocaGateway: quit that one and try again. ` +
      "If you move to another port, pair your phones again.",
  ];
}

function render(status) {
  const failed = status.state === "failed";
  const [title, detail] = describe(status);
  // Rewriting the same text would make a screen reader repeat it.
  if (element("title").textContent !== title) element("title").textContent = title;
  if (element("detail").textContent !== detail) element("detail").textContent = detail;
  element("progress").hidden = failed;
  element("actions").hidden = !failed;
  element("free-port").hidden = status.code !== "port_in_use";
}

async function refresh() {
  render(await invoke("server_status"));
}

function onClick(id, command) {
  element(id).addEventListener("click", async () => {
    try {
      await invoke(command);
      await refresh();
    } catch (error) {
      element("detail").textContent = String(error);
    }
  });
}

onClick("retry", "restart_server");
onClick("free-port", "use_free_port");
onClick("logs", "open_logs");
onClick("quit", "quit");
refresh();
setInterval(refresh, POLL_MS);
