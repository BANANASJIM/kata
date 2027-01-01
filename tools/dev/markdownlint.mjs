import path from "node:path";
import { pathToFileURL } from "node:url";

const prefix = process.env.CONDA_PREFIX;
if (!prefix) {
  throw new Error("CONDA_PREFIX is not set; run inside the Pixi environment");
}
const entry = path.join(prefix, "lib/node_modules/markdownlint-cli2/markdownlint-cli2-bin.mjs");
await import(pathToFileURL(entry).href);
