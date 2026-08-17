"use client";

import { useRouter } from "next/navigation";
import { DragEvent, useState } from "react";
import { API_URL, api } from "@/lib/api";

const AUDIO_SUFFIXES = [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".oga", ".oog", ".webm"];

function fileBaseName(file: File): string {
  const raw = (file.name || "").replaceAll("\\", "/");
  return raw.split("/").pop() || raw;
}

function isJunkFile(file: File): boolean {
  const base = fileBaseName(file).toLowerCase();
  return base === ".ds_store" || base === "thumbs.db" || base === "desktop.ini" || base.startsWith("._");
}

function isAudioFile(file: File): boolean {
  const base = fileBaseName(file).toLowerCase();
  return AUDIO_SUFFIXES.some((ext) => base.endsWith(ext));
}

function mergeByName(existing: File[], incoming: File[]): File[] {
  const map = new Map<string, File>();
  for (const f of existing) map.set(fileBaseName(f).toLowerCase(), f);
  for (const f of incoming) map.set(fileBaseName(f).toLowerCase(), f);
  return Array.from(map.values());
}

export default function DashboardPage() {
  const router = useRouter();
  const [files, setFiles] = useState<File[]>([]);
  const [zip, setZip] = useState<File | NoneFile>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [info, setInfo] = useState("");

  function onDrop(e: DragEvent) {
    e.preventDefault();
    const list = Array.from(e.dataTransfer.files);
    ingest(list);
  }

  function ingest(list: File[], merge = false) {
    const cleaned = list.filter((f) => !isJunkFile(f));
    const skipped = list.length - cleaned.length;
    if (skipped) {
      console.log("upload_skip_junk count=%s", skipped);
    }
    const zips = cleaned.filter((f) => fileBaseName(f).toLowerCase().endsWith(".zip"));
    const rest = cleaned.filter((f) => !fileBaseName(f).toLowerCase().endsWith(".zip"));
    if (zips[0]) {
      setZip(zips[0]);
      console.log("upload_zip_selected name=%s", zips[0].name);
    }
    const nextFiles = rest.length ? (merge ? mergeByName(files, rest) : rest) : files;
    if (rest.length) {
      setFiles(nextFiles);
    }
    const csv = nextFiles.filter((f) => fileBaseName(f).toLowerCase().endsWith(".csv")).length;
    const audio = nextFiles.filter((f) => isAudioFile(f)).length;
    const zipName = zips[0]?.name;
    setInfo(
      zipName && nextFiles.length === 0
        ? `ZIP: ${zipName}`
        : `${audio} audio file${audio === 1 ? "" : "s"} detected, ${csv} manifest found`
    );
    console.log(
      "upload_selected zip=%s files=%s audio=%s merge=%s junk_skipped=%s",
      zipName,
      nextFiles.length,
      audio,
      merge,
      skipped
    );
  }

  async function run() {
    setBusy(true);
    setError("");
    try {
      const created = await api("/batches", { method: "POST" });
      const batchId = created.id as string;
      const form = new FormData();
      if (zip) form.append("archive", zip);
      for (const f of files) form.append("files", f);
      console.log("upload_start batch=%s zip=%s files=%s", batchId, zip?.name, files.length);
      const res = await fetch(`${API_URL}/batches/${batchId}/upload`, {
        method: "POST",
        body: form,
        credentials: "include",
      });
      if (!res.ok) throw new Error(await res.text());
      const uploaded = await res.json();
      const valid = uploaded.validation?.valid_count ?? 0;
      const messages = (uploaded.validation?.messages || []).join(" ");
      console.log(
        "upload_complete batch=%s saved=%s valid=%s messages=%s",
        batchId,
        uploaded.saved,
        valid,
        messages
      );
      if (valid === 0) {
        throw new Error(messages || "No valid audio files found. Include a labels.csv or supported audio.");
      }
      if (messages) setInfo(messages);
      const processed = await api(`/batches/${batchId}/process`, { method: "POST" });
      console.log("process_started batch=%s ok=%s", batchId, processed.ok);
      if (processed.ok === false) {
        throw new Error(processed.error || "Processing did not start");
      }
      router.push(`/batch/${batchId}`);
    } catch (err) {
      console.warn("run_failed", err);
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="mx-auto max-w-3xl px-6 py-12">
      <h1 className="mb-6 text-2xl font-semibold">New Evaluation</h1>
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={onDrop}
        className="rounded-xl border border-dashed border-slate-600 bg-slate-900 p-10 text-center"
      >
        <p className="mb-4 text-slate-300">Drag a ZIP or a folder here</p>
        <p className="mb-4 text-xs text-slate-500">
          Include audio plus labels.csv, or audio only (analysis still runs without labels)
        </p>
        <div className="flex flex-col items-center gap-3 text-sm sm:flex-row sm:justify-center">
          <label className="cursor-pointer rounded-md bg-slate-800 px-4 py-2">
            Choose ZIP
            <input
              type="file"
              accept=".zip"
              className="hidden"
              onChange={(e) => {
                const picked = Array.from(e.target.files || []);
                console.log("upload_zip_picker n=%s", picked.length);
                ingest(picked);
                e.target.value = "";
              }}
            />
          </label>
          <label className="cursor-pointer rounded-md bg-slate-800 px-4 py-2">
            Choose folder
            <input
              type="file"
              multiple
              // @ts-expect-error webkitdirectory is valid in Chromium
              webkitdirectory="true"
              className="hidden"
              onChange={(e) => {
                const picked = Array.from(e.target.files || []);
                console.log("upload_folder_picker n=%s", picked.length);
                ingest(picked);
                e.target.value = "";
              }}
            />
          </label>
        </div>
        {info ? <p className="mt-4 text-sky-300">{info}</p> : null}
      </div>
      {error ? <p className="mt-4 text-red-400">{error}</p> : null}
      <button
        disabled={busy || (!zip && files.length === 0)}
        onClick={run}
        className="mt-6 rounded-md bg-sky-500 px-6 py-2 font-medium text-slate-950 disabled:opacity-40"
      >
        {busy ? "Starting…" : "Run Analysis"}
      </button>
    </main>
  );
}

type NoneFile = File | null;
