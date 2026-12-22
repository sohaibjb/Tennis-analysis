export type Position = number[] | null;
export type Sample = {
  t: number;
  positions: Position[];
  ball: Position;
  speed: number[];
  distance: number[];
};
type Player = {
  top_speed_kmh: number;
  avg_speed_moving_kmh: number;
  distance_m: number;
  shots: number;
  avg_shot_speed_kmh: number | null;
  max_shot_speed_kmh: number | null;
};
export type Shot = {
  frame: number;
  time_s: number;
  player: string;
  speed_kmh: number | null;
  player_court_xy_m: Position;
};
export type Analysis = {
  summary: { frames: number; fps: number; players: { P1_near: Player; P2_far: Player }; shots: Shot[] };
  samples: Sample[];
};
export type Match = { analysis: Analysis; video: string; name: string; demo?: boolean };

export function timestamp(seconds: number, decimals = 0) {
  const ticks = Math.floor(seconds * 10 ** decimals);
  const total = ticks / 10 ** decimals;
  const m = Math.floor(total / 60);
  const s = (total - 60 * m).toFixed(decimals);
  return String(m).padStart(2, "0") + ":" + s.padStart(decimals ? 3 + decimals : 2, "0");
}

export function shotsCSV(shots: Shot[]) {
  return ["frame,time_s,player,speed_kmh,court_x_m,court_y_m",
    ...shots.map(s => [s.frame, s.time_s, s.player, s.speed_kmh, ...(s.player_court_xy_m ?? ["", ""])].join(","))
  ].join("\r\n") + "\r\n";
}

export function nearest(samples: Sample[], time: number) {
  let lo = 0, hi = samples.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].t < time) lo = mid + 1;
    else hi = mid;
  }
  return lo && time - samples[lo - 1].t < samples[lo].t - time ? lo - 1 : lo;
}
