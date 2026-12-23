"use client";

import { useEffect, useRef, useState } from "react";
import { motion, MotionConfig } from "motion/react";
import { ChevronDown, CircleHelp, Download, FileJson, FileSpreadsheet, Film, Play, Upload as UploadIcon, X } from "lucide-react";
import { shotsCSV, type Analysis, type Match } from "../lib/match";
import { Court, Replay } from "./replay";
import { Stats, Timeline } from "./stats";
import Upload from "./upload";
import { LocalSetup, LocalSetupLink } from "./local-setup";

function ExportMenu({ match }: { match: Match }) {
  const menu = useRef<HTMLDetailsElement>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    function away(e: Event) {
      if (menu.current && !menu.current.contains(e.target as Node)) menu.current.open = false;
    }
    document.addEventListener("pointerdown", away);
    return () => document.removeEventListener("pointerdown", away);
  }, []);
  function save(blob: Blob, name: string) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    if (menu.current) menu.current.open = false;
  }
  async function video() {
    try {
      setProblem("Preparing download…");
      const response = await fetch(match.video);
      if (!response.ok) throw new Error();
      save(await response.blob(), "rally-annotated.mp4");
      setProblem("");
    } catch {
      setProblem("Download failed. The video link may have expired.");
    }
  }
  return <details className="export" ref={menu} onKeyDown={e => { if (e.key === "Escape") e.currentTarget.open = false; }}>
    <summary><Download size={17}/>Export<ChevronDown size={15}/></summary>
    <div>
      <button onClick={video}><Film/>Annotated MP4</button>
      <button onClick={() => save(new Blob([shotsCSV(match.analysis.summary.shots)], { type: "text/csv" }), "shots.csv")}><FileSpreadsheet/>Shot list CSV</button>
      <button onClick={() => save(new Blob([JSON.stringify(match.analysis, null, 2)], { type: "application/json" }), "analysis.json")}><FileJson/>Analysis JSON</button>
      {problem && <p role="status">{problem}</p>}
    </div>
  </details>;
}

export default function Dashboard({ demo, connected }: { demo: Analysis; connected: boolean }) {
  const example: Match = { analysis: demo, video: "/demo/rally.mp4", name: "Demo rally", demo: true };
  const [match, setMatch] = useState(example);
  const [time, setTime] = useState(1.867);
  const [dialog, setDialog] = useState<"upload" | "help" | null>(null);
  const [busy, setBusy] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const popup = useRef<HTMLDialogElement>(null);
  const { analysis } = match;
  const { frames, fps } = analysis.summary;
  function seek(t: number) {
    const target = Math.max(0, Math.min(t, frames / fps));
    if (video.current) video.current.currentTime = target;
    setTime(target);
  }
  function open(kind: "upload" | "help") {
    video.current?.pause();
    setDialog(kind);
    popup.current?.showModal();
  }
  function load(next: Match) {
    if (next.video === match.video) seek(0);
    setMatch(next);
    setTime(0);
    setBusy(false);
    popup.current?.close();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
  function tryDemo() {
    const alreadyDemo = match.demo;
    load(example);
    if (alreadyDemo) void video.current?.play().catch(() => {});
  }
  return <MotionConfig reducedMotion="user">
    <header>
      <div className="wrap flex items-center justify-between">
        <div className="brand">
          <img src="/icon.svg" alt="" width="42" height="42" />RallyScope
        </div>
        <nav className="flex items-center">
          <button className="ghost help" aria-label="How it works" onClick={() => open("help")}><CircleHelp size={18}/><span>How it works</span></button>
          <button className="primary" onClick={() => open("upload")}><UploadIcon size={18}/>Upload video</button>
        </nav>
      </div>
    </header>
    <main className="wrap">
      <div className="title-row">
        <div className="title"><h1>Match analysis</h1>
          {match.demo ? <span className="demo-tag"><Play size={12} fill="currentColor"/>Demo rally</span>
            : <button className="ghost" onClick={tryDemo}><Play size={14}/>Try demo</button>}
        </div>
        <ExportMenu key={match.video} match={match}/>
      </div>
      {!match.demo && <p className="file-name">{match.name} · Download your results within an hour.</p>}
      <div className="demo-note">
        <span>This demo works best with short, clear clips. Blur or compression can make the tracker lose the ball.</span>
        <LocalSetupLink />
      </div>
      <motion.div key={match.video} initial={{ opacity: 0.8, y: 5 }} animate={{ opacity: 1, y: 0 }} className="dashboard">
        <Replay match={match} video={video} time={time} tick={setTime} seek={seek}/>
        <Court samples={analysis.samples} time={time}/>
        <Stats analysis={analysis} time={time} seek={seek}/>
        <Timeline shots={analysis.summary.shots} time={time} seek={t => { video.current?.pause(); seek(t); video.current?.scrollIntoView({ block: "nearest", behavior: "smooth" }); }}/>
      </motion.div>
    </main>
    <dialog ref={popup} aria-labelledby="dialog-heading" onClose={() => setDialog(null)}
      onCancel={e => { if (busy) e.preventDefault(); }} onClick={e => { if (!busy && e.target === popup.current) popup.current.close(); }}>
      <div className="dialog-content">
        {!busy && <button className="close" aria-label="Close" onClick={() => popup.current?.close()}><X size={20}/></button>}
        {dialog === "upload" && <Upload connected={connected} onDone={load} onDemo={tryDemo} onBusy={setBusy}/>}
        {dialog === "help" && <>
          <h2 id="dialog-heading">How it works</h2>
          <p>Play the demo to follow the ball and both players. Switch to Paths to see where each player moved during the rally.</p>
          <p>Pick a shot to pause at contact. Compare speed and distance over time, or export the video and data.</p>
          <p>For your own analysis, use a landscape MP4 with both baselines visible. Processing requires the site owner’s analysis key. The replay is silent.</p>
          <LocalSetup />
          <div className="actions"><button className="ghost" onClick={tryDemo}><Play size={16}/>Try demo</button>
            <button className="primary" onClick={() => setDialog("upload")}><UploadIcon size={17}/>Upload video</button></div>
        </>}
      </div>
    </dialog>
  </MotionConfig>;
}
