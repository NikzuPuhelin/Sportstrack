/* Hand-drawn 24x24 line icons (1.6px strokes, round caps).  Static strings only. */

const P = {
  logo: '<path d="M20 12a8 8 0 1 1-2.7-6"/><path d="M20 3.8v4.4h-4.4"/><circle cx="12" cy="12" r="2.3" fill="currentColor" stroke="none"/>',
  live: '<circle cx="12" cy="12" r="1.8" fill="currentColor" stroke="none"/><path d="M8.2 8.2a5.4 5.4 0 0 0 0 7.6M15.8 8.2a5.4 5.4 0 0 1 0 7.6M5.4 5.4a9.4 9.4 0 0 0 0 13.2M18.6 5.4a9.4 9.4 0 0 1 0 13.2"/>',
  history: '<path d="M3.6 12a8.4 8.4 0 1 0 2.5-6"/><path d="M3.6 4.2v4.4h4.4"/><path d="M12 7.6V12l3 2"/>',
  camera: '<rect x="3" y="7" width="18" height="12.5" rx="3"/><circle cx="12" cy="13.2" r="3.4"/><path d="M8.6 7l1.1-2.2h4.6L15.4 7"/>',
  sliders: '<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
  play: '<path d="M8 5.8v12.4l10-6.2z" fill="currentColor"/>',
  pause: '<rect x="7" y="5.5" width="3.6" height="13" rx="1" fill="currentColor" stroke="none"/><rect x="13.4" y="5.5" width="3.6" height="13" rx="1" fill="currentColor" stroke="none"/>',
  stop: '<rect x="6.5" y="6.5" width="11" height="11" rx="2.2" fill="currentColor" stroke="none"/>',
  "step-back": '<path d="M7 6v12"/><path d="M18 6.5v11L10 12z" fill="currentColor"/>',
  "step-fwd": '<path d="M17 6v12"/><path d="M6 6.5v11L14 12z" fill="currentColor"/>',
  download: '<path d="M12 4.5v10.5M7.6 10.8L12 15.2l4.4-4.4M5 19.2h14"/>',
  folder: '<path d="M3.2 7.2a2 2 0 0 1 2-2h3.6l2 2.4h8a2 2 0 0 1 2 2v7.2a2 2 0 0 1-2 2H5.2a2 2 0 0 1-2-2z"/>',
  refresh: '<path d="M19.6 11A7.8 7.8 0 0 0 6 6.6M4.4 13A7.8 7.8 0 0 0 18 17.4"/><path d="M5.2 3.2v3.9h3.9M18.8 20.8v-3.9h-3.9"/>',
  check: '<path d="M5.2 12.6l4.3 4.3L18.8 7.6"/>',
  alert: '<path d="M12 4.2l9 15.6H3z"/><path d="M12 10v4.2M12 17.2v.1"/>',
  info: '<circle cx="12" cy="12" r="8.6"/><path d="M12 11v5.2M12 7.9v.1"/>',
  x: '<path d="M6.2 6.2l11.6 11.6M17.8 6.2L6.2 17.8"/>',
  plus: '<path d="M12 5.5v13M5.5 12h13"/>',
  "chevron-down": '<path d="M6.4 9.4l5.6 5.6 5.6-5.6"/>',
  "chevron-right": '<path d="M9.4 6.4l5.6 5.6-5.6 5.6"/>',
  "arrow-left": '<path d="M19 12H5.4M11 6.2L5.2 12l5.8 5.8"/>',
  search: '<circle cx="11" cy="11" r="6.4"/><path d="M16 16l4 4"/>',
  film: '<rect x="3.2" y="4.5" width="17.6" height="15" rx="3"/><path d="M3.2 9.2h17.6M8 4.5v4.7M16 4.5v4.7M8 14.8h.01M12 14.8h.01M16 14.8h.01"/>',
  users: '<circle cx="9.4" cy="8.4" r="3.2"/><path d="M3.4 19.2c.4-3.2 2.8-5 6-5s5.6 1.8 6 5M16.4 5.6a3 3 0 0 1 0 5.6M18 14.6c1.6.6 2.8 2 3.1 4.6"/>',
  activity: '<path d="M3 12.5h3.8l2.6-7 4.4 13 2.6-6H21"/>',
  flag: '<path d="M5.6 20.4V4M5.6 5h11l-2.4 3.6 2.4 3.6h-11"/>',
  clock: '<circle cx="12" cy="12" r="8.6"/><path d="M12 7.4V12l3 1.8"/>',
  image: '<rect x="3.4" y="4.6" width="17.2" height="14.8" rx="3"/><circle cx="9" cy="10" r="1.7"/><path d="M4 17l4.6-4.4 3.4 3.2 3-2.6L20.4 17"/>',
  sun: '<circle cx="12" cy="12" r="3.8"/><path d="M12 3.4v1.8M12 18.8v1.8M3.4 12h1.8M18.8 12h1.8M6 6l1.3 1.3M16.7 16.7L18 18M18 6l-1.3 1.3M7.3 16.7L6 18"/>',
  moon: '<path d="M19.6 14.2A7.9 7.9 0 0 1 9.8 4.4a7.9 7.9 0 1 0 9.8 9.8z"/>',
  monitor: '<rect x="3.2" y="4.6" width="17.6" height="12" rx="2.4"/><path d="M8.6 20h6.8M12 16.6V20"/>',
  grid: '<rect x="4" y="4" width="6.6" height="6.6" rx="1.6"/><rect x="13.4" y="4" width="6.6" height="6.6" rx="1.6"/><rect x="4" y="13.4" width="6.6" height="6.6" rx="1.6"/><rect x="13.4" y="13.4" width="6.6" height="6.6" rx="1.6"/>',
  file: '<path d="M6.4 3.8h7.2l4.6 4.6v10.8a1.6 1.6 0 0 1-1.6 1.6H6.4a1.6 1.6 0 0 1-1.6-1.6V5.4a1.6 1.6 0 0 1 1.6-1.6z"/><path d="M13.4 3.9v4.6h4.6"/>',
  rotate: '<path d="M4 12a8 8 0 0 1 13.7-5.6L20 8.6M20 4v4.6h-4.6"/>',
  pitch: '<rect x="3.4" y="5.6" width="17.2" height="12.8" rx="2.4"/><path d="M12 5.6v12.8"/><circle cx="12" cy="12" r="2.6"/>',
  target: '<circle cx="12" cy="12" r="8.4"/><circle cx="12" cy="12" r="4.4"/><circle cx="12" cy="12" r="1" fill="currentColor"/>',
  copy: '<rect x="8.4" y="8.4" width="11" height="11" rx="2.4"/><path d="M15.6 8.4V6.2a2 2 0 0 0-2-2H6.2a2 2 0 0 0-2 2v7.4a2 2 0 0 0 2 2h2.2"/>',
  wifi: '<path d="M4 9.4a12 12 0 0 1 16 0M7 12.6a8 8 0 0 1 10 0M10 15.8a4 4 0 0 1 4 0"/><circle cx="12" cy="19" r="1" fill="currentColor" stroke="none"/>',
};

/** An <svg> element for the named icon. */
export function icon(name, size = 20, cls = "") {
  const body = P[name];
  if (body === undefined) throw new Error(`unknown icon: ${name}`);
  const wrap = document.createElement("span");
  wrap.innerHTML =
    `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" ` +
    `stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" class="${cls}">${body}</svg>`;
  return wrap.firstChild;
}

export const ICON_NAMES = Object.keys(P);
