import fs from "fs";
import path from "path";
import { spawn } from "child_process";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.join(__dirname, "..", "..", "..");
const SCORER = path.join(PROJECT_ROOT, "ml", "score_upload.py");
const VENV_PYTHON_CANDIDATES = [
  path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe"),
  path.join(PROJECT_ROOT, ".venv", "bin", "python"),
];
const SCORE_TIMEOUT_MS = 10 * 60 * 1000;

function pythonCommand() {
  if (process.env.SCORER_PYTHON) return process.env.SCORER_PYTHON;
  for (const candidate of VENV_PYTHON_CANDIDATES) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return process.platform === "win32" ? "python" : "python3";
}

function runScorer(filePath, mode) {
  return new Promise((resolve) => {
    const child = spawn(pythonCommand(), [SCORER, filePath, "--mode", mode], {
      cwd: PROJECT_ROOT,
      windowsHide: true,
    });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      child.kill();
    }, SCORE_TIMEOUT_MS);
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });
    child.on("error", () => {
      clearTimeout(timer);
      resolve({
        ok: false,
        status: "rejected",
        message: "The dataset scorer could not be started.",
        rows: null,
        columns: null,
      });
    });
    child.on("close", () => {
      clearTimeout(timer);
      try {
        const line = stdout.trim().split(/\r?\n/).filter(Boolean).pop();
        resolve(JSON.parse(line));
      } catch {
        if (stderr.trim()) console.error("[score-upload] scorer crashed:", stderr.trim());
        resolve({
          ok: false,
          status: "rejected",
          message:
            "The scoring service is unavailable on this server right now, so the file could not be checked. Please try again later.",
          rows: null,
          columns: null,
        });
      }
    });
  });
}

export function validateUploadFile(filePath) {
  return runScorer(filePath, "validate");
}

export function scoreUploadFile(filePath) {
  return runScorer(filePath, "score");
}
