import { useEffect, useRef, useState } from "react";
import { Check, CircleAlert, CloudUpload, FileVideo, LockKeyhole, Play, X } from "lucide-react";
import type { Match } from "../lib/match";
import { MAX_BYTES } from "../lib/cloud";
import { LocalSetup } from "./local-setup";

type Progress = { stage: string; progress: number };
type Result = Progress & Match & { status: string; upload: string; ticket: string; error?: string };

async function request(body: object, signal: AbortSignal): Promise<Result> {
  const response = await fetch("/api/analysis", {
    method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" }, signal,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Unable to start analysis.");
  return data;
}

function sendVideo(url: string, file: File, update: (v: number) => void, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", url);
    xhr.setRequestHeader("Content-Type", "video/mp4");
    const failed = () => reject(new Error("Upload failed. Check your connection and try again."));
    xhr.upload.onprogress = e => update(Math.round(e.loaded / file.size * 100));
    xhr.onload = () => xhr.status >= 200 && xhr.status < 300 ? resolve() : failed();
    xhr.onerror = xhr.ontimeout = failed;
    xhr.timeout = 30 * 60_000;
    xhr.onabort = () => reject(new DOMException("Cancelled", "AbortError"));
    signal.addEventListener("abort", () => xhr.abort(), { once: true });
    xhr.send(file);
  });
}

function inspect(file: File) {
  return new Promise<void>((resolve, reject) => {
    const clip = document.createElement("video");
    clip.preload = "metadata";
    const url = URL.createObjectURL(file);
    const timer = setTimeout(() => done("Could not read this video."), 12000);
    function done(error?: string) {
      clearTimeout(timer);
      clip.onloadedmetadata = clip.onerror = null;
      URL.revokeObjectURL(url);
      if (error) reject(new Error(error));
      else resolve();
    }
    clip.onerror = () => done("This clip cannot be played. Try an H.264 MP4.");
    clip.onloadedmetadata = () => {
      if (!Number.isFinite(clip.duration) || clip.duration > 300 || clip.duration <= 0 ||
          clip.videoWidth > 1920 || clip.videoHeight > 1080 || clip.videoWidth < 320 ||
          clip.videoHeight < 180 || clip.videoWidth < clip.videoHeight)
        done("Use a landscape MP4 between 320×180 and 1920×1080, up to 5 minutes.");
      else done();
    };
    clip.src = url;
  });
}

export default function Upload({ connected, onDone, onDemo, onBusy }: {
  connected: boolean; onDone: (match: Match) => void; onDemo: () => void; onBusy: (busy: boolean) => void;
}) {
  const [file, setFile] = useState<File>();
  const [key, setKey] = useState("");
  const [over, setOver] = useState(false);
  const [error, setError] = useState("");
  const [progress, setProgress] = useState<Progress>();
  const active = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const pending = useRef<{ name: string; ticket: string } | null>(null);

  useEffect(() => () => active.current?.abort(), []);
  function select(next?: File) {
    setError("");
    if (!next) return;
    if (!next.name.toLowerCase().endsWith(".mp4") || !next.size || next.size > MAX_BYTES) {
      setFile(undefined);
      return setError("Select an MP4 file up to 250 MB.");
    }
    setFile(next);
  }

  async function run() {
    if (!connected || progress || (!file && !pending.current)) return;
    const controller = new AbortController();
    const signal = controller.signal;
    active.current = controller;
    setError("");
    onBusy(true);
    try {
      if (!pending.current && file) {
        setProgress({ stage: "Checking video", progress: 0 });
        await inspect(file);
        const { upload, ticket } = await request({ action: "upload", key }, signal);
        setKey("");
        await sendVideo(upload, file, progress => setProgress({ stage: "Uploading", progress }), signal);
        pending.current = { ticket, name: file.name };
      }
      const { ticket, name } = pending.current!;
      setProgress({ stage: "Starting analysis", progress: 0 });
      await request({ action: "start", ticket }, signal);
      while (!signal.aborted) {
        const state = await request({ action: "status", ticket }, signal);
        if (state.status === "failed") {
          pending.current = null;
          throw new Error(state.stage);
        }
        if (state.status === "ready") {
          onDone({ analysis: state.analysis, video: state.video, name });
          return;
        }
        setProgress(state);
        await new Promise(resolve => setTimeout(resolve, 3000));
      }
    } catch (e) {
      if (!signal.aborted) setError(e instanceof Error ? e.message : "Please retry.");
    } finally {
      if (!signal.aborted) {
        setProgress(undefined);
        onBusy(false);
      }
    }
  }

  return <>
    <h2 id="dialog-heading">Analyze a video</h2>
    <p>Start with 5–15 seconds of original footage. Keep the camera steady and both baselines in view.</p>
    {progress ? <div className="working" role="status">
      <div className="flex justify-between"><strong>{progress.stage}</strong><span>{progress.progress}%</span></div>
      <progress max={100} value={progress.progress} />
      <p>Keep this page open while your video is processed.</p>
    </div> : <>
      {!pending.current && <>
        <input ref={input} type="file" accept="video/mp4,.mp4" hidden onChange={e => { select(e.target.files?.[0]); e.target.value = ""; }} />
        <button className={"drop " + (over ? "over" : "")} onClick={() => input.current?.click()}
          onDragOver={e => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
          onDrop={e => { e.preventDefault(); setOver(false); select(e.dataTransfer.files[0]); }}>
          {file ? <FileVideo size={32}/> : <CloudUpload size={32}/>}
          <strong>{file ? file.name : "Drop your video here or browse"}</strong>
          {file && <span>{(file.size / 1024 ** 2).toFixed(1)} MB · Click to replace</span>}
          <span>Landscape MP4 · Up to 250 MB · 5 min · 1080p · 60 fps</span>
        </button>
        <p className="tracking-note"><strong>Why tracking can miss shots</strong> To reduce processing time, the demo scales frames to 640 pixels on the long side for ball detection. A small or blurred ball can disappear at that size, affecting shot counts and speed estimates.</p>
        {connected ? <>
          <label className="key-label"><LockKeyhole size={15}/> Analysis key
            <input type="password" placeholder="Enter your access key" value={key} onChange={e => setKey(e.target.value)} autoComplete="off"/>
          </label>
          <p className="notice">Cloud processing can take several minutes. Private files expire after one day. Compute and storage charges may apply.</p>
        </> : <p className="notice">Demo mode is active. Connect Modal and private Vercel Blob storage to analyze new videos. Your file stays on this device.</p>}
      </>}
      {error && <div role="alert"><CircleAlert size={18}/>{error}</div>}
      <div className="actions">
        <button className="ghost" onClick={onDemo}><Play size={16}/> Try demo</button>
        <button className="primary" onClick={run} disabled={!connected || (!pending.current && (!file || !key))}>
          {pending.current ? "Retry connection" : "Analyze video"} <Check size={18}/>
        </button>
      </div>
      {pending.current && <button className="reset" onClick={() => { pending.current = null; setFile(undefined); setError(""); }}><X size={14}/>Start over</button>}
      {!pending.current && <LocalSetup />}
    </>}
  </>;
}
