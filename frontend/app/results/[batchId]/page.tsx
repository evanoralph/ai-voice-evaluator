"use client";

import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import { API_URL, api } from "@/lib/api";

export default function ResultsPage() {
  const params = useParams<{ batchId: string }>();
  const [batch, setBatch] = useState<any>(null);
  const [selected, setSelected] = useState<any>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api(`/batches/${params.batchId}`)
      .then(setBatch)
      .catch((err) => setError(err instanceof Error ? err.message : "load failed"));
  }, [params.batchId]);

  async function download(kind: "csv" | "json") {
    const ext = kind === "csv" ? "csv" : "json";
    const res = await fetch(`${API_URL}/batches/${params.batchId}/export.${ext}`, {
      credentials: "include",
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `batch_${params.batchId}.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
    console.log("download", ext);
  }

  if (error) return <main className="p-8 text-red-400">{error}</main>;
  if (!batch) return <main className="p-8">Loading…</main>;

  const files = batch.files || [];
  console.log("results_loaded batch=%s files=%s status=%s", params.batchId, files.length, batch.status);
  return (
    <main className="mx-auto max-w-6xl px-6 py-12">
      <h1 className="text-2xl font-semibold">Evaluation Batch</h1>
      <p className="mt-2 text-slate-400">
        {batch.processed} / {batch.total} Completed
      </p>
      {batch.validation?.messages?.length ? (
        <p className="mt-2 text-sm text-amber-300">{batch.validation.messages.join(" ")}</p>
      ) : null}
      {files.length === 0 ? (
        <p className="mt-4 text-amber-300">No files were processed. Upload audio (and optional labels.csv) then run analysis again.</p>
      ) : null}
      <div className="mt-4 flex gap-3">
        <button className="rounded-md bg-slate-800 px-4 py-2" onClick={() => download("csv")}>
          Download CSV
        </button>
        <button className="rounded-md bg-slate-800 px-4 py-2" onClick={() => download("json")}>
          Download JSON
        </button>
      </div>
      <div className="mt-6 overflow-x-auto rounded-xl border border-slate-800">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-900 text-slate-400">
            <tr>
              <th className="px-3 py-2">Filename</th>
              <th className="px-3 py-2">Emotion</th>
              <th className="px-3 py-2">Intensity</th>
              <th className="px-3 py-2">Noise</th>
              <th className="px-3 py-2">Quality</th>
              <th className="px-3 py-2">Confidence</th>
              <th className="px-3 py-2">Status</th>
            </tr>
          </thead>
          <tbody>
            {files.map((f: any) => (
              <tr
                key={f.name}
                className="cursor-pointer border-t border-slate-800 hover:bg-slate-900"
                onClick={() => setSelected(f)}
              >
                <td className="px-3 py-2">{f.name}</td>
                <td className="px-3 py-2 capitalize">{f.result?.emotional_tone || "—"}</td>
                <td className="px-3 py-2 capitalize">{f.result?.emotional_intensity || "—"}</td>
                <td className="px-3 py-2">
                  {f.result?.background_noise_present ? f.result.background_noise_type : "None"}
                </td>
                <td className="px-3 py-2">{f.result?.audio_quality || "—"}</td>
                <td className="px-3 py-2">
                  {f.result ? `${Math.round(f.result.confidence * 100)}%` : "—"}
                </td>
                <td className="px-3 py-2">{f.status}{f.error ? ` — ${f.error}` : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {selected?.result ? (
        <pre className="mt-6 overflow-x-auto rounded-xl bg-slate-900 p-4 text-xs text-slate-200">
          {JSON.stringify({ name: selected.name, result_json: selected.result }, null, 2)}
        </pre>
      ) : null}
    </main>
  );
}
