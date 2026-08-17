"use client";

import { useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import { api } from "@/lib/api";

type FileRow = { name: string; status: string; error?: string | null };

export default function BatchPage() {
  const params = useParams<{ batchId: string }>();
  const router = useRouter();
  const [batch, setBatch] = useState<any>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let timer: ReturnType<typeof setInterval>;
    async function tick() {
      try {
        const data = await api(`/batches/${params.batchId}`);
        setBatch(data);
        console.log("progress", data.processed, "/", data.total, data.current_file);
        if (data.status === "Completed") {
          console.log("batch_completed id=%s processed=%s", params.batchId, data.processed);
          router.push(`/results/${params.batchId}`);
        }
        if (data.status === "Failed") {
          console.warn("batch_failed id=%s error=%s", params.batchId, data.error);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load batch");
      }
    }
    tick();
    timer = setInterval(tick, 1000);
    return () => clearInterval(timer);
  }, [params.batchId, router]);

  if (error) return <main className="p-8 text-red-400">{error}</main>;
  if (!batch) return <main className="p-8 text-slate-400">Loading…</main>;

  const percent = batch.percent || 0;
  return (
    <main className="mx-auto max-w-3xl px-6 py-12">
      <h1 className="text-2xl font-semibold">Evaluation Batch</h1>
      <p className="mt-2 text-slate-400">
        {batch.processed} / {batch.total} processed
      </p>
      <div className="mt-4 h-3 overflow-hidden rounded-full bg-slate-800">
        <div className="h-full bg-sky-500" style={{ width: `${percent}%` }} />
      </div>
      <p className="mt-3 text-sm text-slate-300">
        {batch.current_file ? `Processing ${batch.current_file}` : batch.status}
      </p>
      {batch.error ? <p className="mt-2 text-red-400">{batch.error}</p> : null}
      {batch.validation?.messages?.length ? (
        <p className="mt-2 text-sm text-amber-300">{batch.validation.messages.join(" ")}</p>
      ) : null}
      <ul className="mt-8 space-y-2 text-sm">
        {(batch.files || []).map((f: FileRow) => (
          <li key={f.name} className="flex justify-between rounded border border-slate-800 px-3 py-2">
            <span>{f.name}</span>
            <span className={f.status === "Failed" ? "text-red-400" : "text-slate-400"}>
              {f.status}
              {f.error ? ` — ${f.error}` : ""}
            </span>
          </li>
        ))}
      </ul>
    </main>
  );
}
