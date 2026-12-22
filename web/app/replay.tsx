import { useEffect, useRef, useState } from "react";
import { Expand, Pause, Play, RotateCcw, StepBack, StepForward } from "lucide-react";
import { nearest, timestamp, type Match, type Position, type Sample } from "../lib/match";

type Controls = { match: Match; time: number; video: React.RefObject<HTMLVideoElement | null>;
  seek: (time: number) => void; tick: (time: number) => void };

export function Replay({ match, time, video, seek, tick }: Controls) {
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  const [failed, setFailed] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const { frames, fps, shots } = match.analysis.summary;
  const duration = frames / fps;
  const done = time >= duration - 0.001;

  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    const advance = () => {
      if (video.current) tick(video.current.currentTime);
      frame = requestAnimationFrame(advance);
    };
    advance();
    return () => cancelAnimationFrame(frame);
  }, [playing, video, tick]);

  function toggle() {
    const player = video.current;
    if (!player) return;
    if (playing) player.pause();
    else {
      if (done) seek(0);
      void player.play().catch(e => { if (e.name !== "AbortError") setFailed(true); });
    }
  }
  async function fullscreen() {
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (box.current?.requestFullscreen) await box.current.requestFullscreen();
    else (video.current as (HTMLVideoElement & { webkitEnterFullscreen?: () => void }) | null)?.webkitEnterFullscreen?.();
  }
  return <div className="replay" ref={box}>
    <video playsInline muted preload="auto" ref={video} src={match.video} aria-label="Annotated tennis rally"
      poster={match.demo ? "/demo/poster.jpg" : undefined}
      onLoadedMetadata={() => { if (match.demo) seek(1.867); }}
      onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
      onTimeUpdate={e => tick(e.currentTarget.currentTime)} onEnded={() => { setPlaying(false); tick(duration); }}
      onError={() => setFailed(true)} />
    {failed ? <div className="video-error">Playback unavailable. Try downloading the video or reopening the demo.</div> :
      <button className="video-surface" onClick={toggle} aria-label={playing ? "Pause rally" : "Play rally"}>
        {!playing && <span className="big-play">{done ? <RotateCcw size={26}/> : <Play size={27} fill="currentColor"/>}</span>}
      </button>}
    <div className="controls">
      <div className="scrubber">
        <div className="rail"><div style={{ width: Math.min(100, time / duration * 100) + "%" }}/></div>
        {shots.map(shot => <i key={shot.frame} style={{ left: shot.time_s / duration * 100 + "%" }}/>)}
        <input aria-label="Seek rally" type="range" min={0} max={duration} step="any" value={Math.min(time, duration)}
          onChange={e => seek(Number(e.target.value))}/>
      </div>
      <div className="flex items-center gap-3">
        <button aria-label={playing ? "Pause" : "Play"} onClick={toggle}>{playing ? <Pause fill="currentColor" size={18}/> : <Play fill="currentColor" size={18}/>}</button>
        <button className="frame" aria-label="Previous frame" onClick={() => { video.current?.pause(); seek(time - 1 / fps); }}><StepBack size={17}/></button>
        <button className="frame" aria-label="Next frame" onClick={() => { video.current?.pause(); seek(time + 1 / fps); }}><StepForward size={17}/></button>
        <span className="clock">{timestamp(time)} <span>/ {timestamp(duration)}</span></span>
        <button className="rate ml-auto" aria-label="Change playback speed" onClick={() => {
          const rates = [0.25, 0.5, 1, 1.5, 2];
          const next = rates[(rates.indexOf(rate) + 1) % rates.length];
          if (video.current) video.current.playbackRate = next;
          setRate(next);
        }}>{rate}×</button>
        <button aria-label="Fullscreen" onClick={fullscreen}><Expand size={19}/></button>
      </div>
    </div>
  </div>;
}

function CourtIcon() {
  return <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" aria-hidden="true">
    <rect x="2" y="5" width="20" height="14" rx="1.5"/><path d="M2 8h20M2 16h20M12 3v18M7 8v8M17 8v8M7 12h10"/>
  </svg>;
}

function point(xy: Position) {
  if (!xy || Math.abs(xy[0]) > 10 || Math.abs(xy[1]) > 17.5) return null;
  return { x: 128 + xy[0] * 10, y: 180 + xy[1] * 10 };
}
function trail(history: Sample[], side: number) {
  let move = true;
  return history.map(s => {
    const p = point(s.positions[side]);
    if (!p) { move = true; return ""; }
    const segment = (move ? "M" : "L") + p.x + " " + p.y;
    move = false;
    return segment;
  }).join("");
}

export function Court({ samples, time }: { samples: Sample[]; time: number }) {
  const [paths, setPaths] = useState(false);
  const index = nearest(samples, time);
  const current = samples[index];
  const ball = point(current.ball);
  const history = paths ? samples : samples.slice(Math.max(0, index - 12), index + 1);
  return <section className="panel court-panel">
    <div className="panel-head"><h2><CourtIcon/>Court view</h2>
      <div className="segment">
        <button aria-pressed={!paths} onClick={() => setPaths(false)}>Live</button>
        <button aria-pressed={paths} onClick={() => setPaths(true)}>Paths</button>
      </div>
    </div>
    <div className="court-map">
      <svg viewBox="0 0 256 360" role="img" aria-label={paths ? "Full rally player paths" : "Current player and ball positions"}>
        <rect x="57.15" y="45" width="141.7" height="270" fill="var(--court-edge)" rx="3" />
        <g stroke="var(--mint)" strokeWidth="1.35" fill="var(--clay)">
          <rect x="73.15" y="61.15" width="109.7" height="237.7"/>
          <path d="M86.85 61.15V298.85M169.15 61.15V298.85M86.85 116H169.15M86.85 244H169.15M128 116V244M128 61.15v5M128 298.85v-5"/>
          <path d="M64 180H192" stroke="var(--mint)" strokeWidth="2.2"/>
        </g>
        {[0,1].map(i => <path key={i} d={trail(history, i)} fill="none" stroke={i ? "var(--far)" : "var(--near)"}
          strokeLinecap="round" strokeLinejoin="round" strokeWidth={paths ? 2.2 : 2.8} opacity={paths ? 0.85 : 0.5}/>)}
        {current.positions.map((pos, i) => {
          const p = point(pos);
          return p && <g key={i} transform={"translate(" + p.x + "," + p.y + ")"} fill={i ? "var(--far)" : "var(--near)"}>
            <circle r="16" opacity=".15"/><circle r="9" stroke="var(--bg)" strokeWidth="2"/>
            <text x={p.x > 200 ? -40 : 16} y="5" fontSize="15" fontWeight="800" stroke="var(--bg)" strokeWidth="3" paintOrder="stroke">P{i+1}</text>
          </g>;
        })}
        {ball && <g fill="var(--lime)"><circle cx={ball.x} cy={ball.y} r="10" opacity=".16"/><circle cx={ball.x} cy={ball.y} r="5.5" stroke="var(--bg)" strokeWidth="1.5"/></g>}
      </svg>
    </div>
    <div className="court-stats">{current.speed.map((speed, i) => <div key={i}>
      <span className={"player p" + (i+1)}><i/>P{i+1}</span>
      <strong>{current.positions[i] ? speed.toFixed(1) : "–"}</strong><small>km/h</small>
    </div>)}</div>
  </section>;
}
