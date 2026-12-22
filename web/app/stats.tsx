import { useState } from "react";
import { Activity, ChartNoAxesColumn, CirclePlay, ListVideo } from "lucide-react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine } from "recharts";
import { type Analysis, type Shot, timestamp } from "../lib/match";

const metrics = [
  ["distance_m", "Distance covered", "m"],
  ["top_speed_kmh", "Top speed", "km/h"],
  ["avg_speed_moving_kmh", "Avg. moving speed", "km/h"],
  ["shots", "Shots", ""],
  ["avg_shot_speed_kmh", "Avg. shot speed", "km/h"],
  ["max_shot_speed_kmh", "Fastest shot", "km/h"],
] as const;

export function Stats({ analysis, time, seek }: { analysis: Analysis; time: number; seek: (time: number) => void }) {
  const [view, setView] = useState("Stats");
  const { P1_near: p1, P2_far: p2 } = analysis.summary.players;
  const speed = view === "Speed";
  const unit = speed ? "km/h" : "m";
  return <section className="panel stats">
    <div className="panel-head">
      <h2>{view === "Stats" ? <ChartNoAxesColumn/> : <Activity/>}Player comparison</h2>
      <div className="segment">{["Stats", "Speed", "Distance"].map(item =>
        <button key={item} aria-pressed={view === item} onClick={() => setView(item)}>{item}</button>
      )}</div>
    </div>
    <div className="opponents">
      <span className="player p1"><i/>Player 1 <small>Near</small></span>
      <span className="player p2"><i/>Player 2 <small>Far</small></span>
    </div>
    {view === "Stats" ? <div>{metrics.map(([key, name, suffix]) => {
      const a = p1[key], b = p2[key];
      const max = Math.max(a ?? 0, b ?? 0, 0.01);
      const format = (n: number | null) => n === null ? "–" : n.toFixed(suffix ? 1 : 0);
      return <div key={key} className="metric">
        <strong>{format(a)} <small>{a !== null && suffix}</small></strong>
        <div className="bar"><span style={{width: (a ?? 0) * 100 / max + "%"}}/></div>
        <span>{name}</span>
        <div className="bar"><span style={{width: (b ?? 0) * 100 / max + "%"}}/></div>
        <strong>{format(b)} <small>{b !== null && suffix}</small></strong>
      </div>;
    })}</div> : <div className="chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={analysis.samples} margin={{ top: 15, right: 18, bottom: 12, left: 0 }}
          onClick={e => { if (typeof e.activeLabel === "number") seek(e.activeLabel); }}>
          <CartesianGrid vertical={false} stroke="var(--rule)" strokeDasharray="4 4"/>
          <XAxis dataKey="t" type="number" domain={["dataMin","dataMax"]} tickFormatter={v => timestamp(v)} stroke="var(--muted)" tickLine={false} minTickGap={30} fontSize={12}/>
          <YAxis tickFormatter={v => v + " " + unit} width={76} stroke="var(--muted)" axisLine={false} tickLine={false} fontSize={12}/>
          <Tooltip labelFormatter={v => timestamp(Number(v), 1)} contentStyle={{ backgroundColor: "var(--bg)", border: "1px solid var(--rule)", borderRadius: "var(--control-radius)" }}/>
          {[0,1].map(i => <Line key={i} type="linear" dataKey={(speed ? "speed" : "distance") + "[" + i + "]"}
            name={"Player " + (i+1)} stroke={i ? "var(--far)" : "var(--near)"} strokeWidth={2} dot={false} unit={" " + unit} isAnimationActive={false}/>)}
          <ReferenceLine x={time} stroke="var(--lime)" strokeDasharray="4 3"/>
        </LineChart>
      </ResponsiveContainer>
    </div>}
    <p className="footnote">Shot speeds are estimated averages between hits. Player labels follow court sides.</p>
  </section>;
}

export function Timeline({ shots, time, seek }: { shots: Shot[]; time: number; seek: (time: number) => void }) {
  const active = shots.findLastIndex(s => s.time_s <= time + 0.001);
  return <section className="panel timeline">
    <div className="panel-head"><h2><ListVideo/>Shot timeline</h2><span className="count">{shots.length} {shots.length === 1 ? "shot" : "shots"}</span></div>
    <div className="shot-list">
      {shots.length === 0 && <p>No hits detected in this clip.</p>}
      {shots.map((s,i) => <button key={s.frame} aria-current={active === i} onClick={() => seek(s.time_s)}
        aria-label={"Jump to shot " + (i+1) + " at " + timestamp(s.time_s, 1)}>
        <CirclePlay size={20}/><span className="shot-time">{timestamp(s.time_s,1)}</span>
        <span className={"player " + s.player.toLowerCase()}><i/>{s.player}</span>
        <strong>{s.speed_kmh === null ? "–" : <>{s.speed_kmh.toFixed(1)} <small>km/h</small></>}</strong>
      </button>)}
    </div>
    <p className="footnote">Select a shot to jump to contact. The last hit has no measured speed.</p>
  </section>;
}
