// Updates a list of elements in place. Redrawing from scratch would drop the keyboard focus, a press under way and
// the scroll position every time an agent does something.
export function patch(parent, items) {
  const focused = document.activeElement;
  const old = new Map([...parent.children].map((element) => [element.dataset.key, element]));
  const wanted = items.map(({ key, create, fill }) => {
    const element = old.get(key) ?? create();
    old.delete(key);
    element.dataset.key = key;
    fill?.(element);
    return element;
  });
  for (const element of old.values()) element.remove();
  wanted.forEach((element, index) => {
    if (parent.children[index] !== element) parent.insertBefore(element, parent.children[index] ?? null);
  });
  if (focused !== document.activeElement && focused?.isConnected) focused.focus({ preventScroll: true });
}

export function write(element, text) {
  if (element.textContent !== text) element.textContent = text;
}

export function make(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}
