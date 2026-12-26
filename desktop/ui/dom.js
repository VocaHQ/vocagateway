/** Creates an element. Text only ever becomes a text node, never markup. */
export function h(tag, attributes = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
    else if (name in element && typeof value !== "string") element[name] = value;
    else element.setAttribute(name, value === true ? "" : value);
  }
  element.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
  return element;
}

/**
 * Shows `items` in `parent`, rebuilding only those that changed. Everything here
 * is polled, and rebuilding the rest would drop a selection or the focus.
 */
export function keyed(parent, items, id, build) {
  const old = new Map([...parent.children].map((child) => [child.dataset.id, child]));
  const next = items.map((item) => {
    const key = String(id(item));
    const version = JSON.stringify(item);
    const current = old.get(key);
    if (current?.version === version) return current;
    const element = build(item);
    element.dataset.id = key;
    element.version = version;
    if (current?.contains(document.activeElement)) {
      current.replaceWith(element);
      element.querySelector("button, a, select")?.focus();
    }
    return element;
  });
  next.forEach((element, index) => {
    if (parent.children[index] !== element) parent.insertBefore(element, parent.children[index] ?? null);
  });
  while (parent.children.length > next.length) parent.lastElementChild.remove();
}

const languageNames = new Intl.DisplayNames([navigator.language, "en"], { type: "language" });

export function languageName(code) {
  try {
    return languageNames.of(code) ?? code;
  } catch {
    return code;
  }
}

export function notify(message) {
  const notice = h("p", {}, message);
  document.getElementById("notices").replaceChildren(notice);
  setTimeout(() => notice.remove(), 6000);
}

/** Runs what a button does, with the button off meanwhile and any error shown. */
export function action(run) {
  return async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      await run(event);
    } catch (error) {
      notify(error.message ?? String(error));
    } finally {
      button.disabled = false;
    }
  };
}
