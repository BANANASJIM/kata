import { readFileSync } from "node:fs";
import validator from "vrm-validator";

const report = await validator.validateBytes(new Uint8Array(readFileSync(process.argv[2])));
process.stdout.write(`${JSON.stringify(report)}\n`);
process.exitCode = report.issues.numErrors === 0 ? 0 : 1;
