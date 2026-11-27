/* Number, time and unit formatting. */

const pad = (n, w = 2) => String(Math.trunc(n)).padStart(w, "0");

/** 72.4 -> "1:12.4"; 3725 -> "1:02:05". */
export function clock(sec, decimals = 0) {
  if (!Number.isFinite(sec)) return "–";
  const neg = sec < 0;
  sec = Math.abs(sec);
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  const secs = decimals ? s.toFixed(decimals).padStart(3 + decimals, "0") : pad(s);
  return `${neg ? "-" : ""}${h ? `${h}:${pad(m)}` : m}:${secs}`;
}

/** 5.96 -> "6 s"; 72 -> "1 min 12 s"; 3900 -> "1 h 05 min". */
export function duration(sec) {
  if (sec === null || sec === undefined || !Number.isFinite(sec)) return "–";
  if (sec < 60) return `${sec < 10 ? sec.toFixed(1) : Math.round(sec)} s`;
  if (sec < 3600) return `${Math.floor(sec / 60)} min ${pad(sec % 60)} s`;
  return `${Math.floor(sec / 3600)} h ${pad((sec % 3600) / 60)} min`;
}

export function bytes(n) {
  if (!Number.isFinite(n)) return "–";
  const units = ["B", "kB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1000 && i < units.length - 1) { n /= 1000; i++; }
  return `${n >= 100 || i === 0 ? Math.round(n) : n.toFixed(1)} ${units[i]}`;
}

export function when(iso) {
  const d = iso ? new Date(iso) : null;
  if (!d || Number.isNaN(d.getTime())) return { day: "Unknown date", time: "", full: "" };
  const now = new Date();
  const startOf = (x) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const days = Math.round((startOf(now) - startOf(d)) / 86400000);
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const dayStr = d.toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" });
  const day = days === 0 ? "Today" : days === 1 ? "Yesterday" : dayStr;
  return { day, time, full: `${dayStr} ${d.getFullYear()}, ${time}` };
}

export function greeting() {
  const h = new Date().getHours();
  return h < 5 ? "Late night" : h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
}

export const SPEED_UNITS = {
  ms: { label: "m/s", factor: 1 },
  kmh: { label: "km/h", factor: 3.6 },
  mph: { label: "mph", factor: 2.236936 },
};

/** Convert a speed in m/s to the user's unit. */
export function speedValue(v, units) {
  return v === null || v === undefined ? null : v * (SPEED_UNITS[units] || SPEED_UNITS.ms).factor;
}

export function speedText(v, units, decimals = 1) {
  const x = speedValue(v, units);
  return x === null || !Number.isFinite(x) ? "–" : x.toFixed(decimals);
}

export const speedUnit = (units) => (SPEED_UNITS[units] || SPEED_UNITS.ms).label;

export function meters(m) {
  if (m === null || m === undefined || !Number.isFinite(m)) return "–";
  return m >= 1000 ? `${(m / 1000).toFixed(2)} km` : `${m.toFixed(m < 10 ? 1 : 0)} m`;
}

export const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export const JOINT_LABELS = {
  left_elbow: "Left elbow", right_elbow: "Right elbow",
  left_shoulder: "Left shoulder", right_shoulder: "Right shoulder",
  left_hip: "Left hip", right_hip: "Right hip",
  left_knee: "Left knee", right_knee: "Right knee",
};

export const EVENT_LABELS = {
  strike: "Strike", release: "Release", possession_start: "Possession", possession_end: "Possession ended",
};
