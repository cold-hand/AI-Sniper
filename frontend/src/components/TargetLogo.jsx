// Snazzy target logo: layered rings, rotating dashes, crosshair ticks and a
// breathing outer pulse, all vector - no image assets.
export default function TargetLogo() {
  return (
    <svg
      viewBox="0 0 96 96"
      className="logo"
      role="img"
      aria-label="AI-Sniper target logo"
      data-testid="target-logo"
    >
      <defs>
        <radialGradient id="logo-bullseye" cx="50%" cy="42%" r="65%">
          <stop offset="0%" stopColor="#fecdd3" />
          <stop offset="45%" stopColor="#f43f5e" />
          <stop offset="100%" stopColor="#881337" />
        </radialGradient>
        <linearGradient id="logo-ring" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#fb7185" />
          <stop offset="100%" stopColor="#be123c" />
        </linearGradient>
      </defs>

      {/* breathing outer halo */}
      <circle className="logo-pulse" cx="48" cy="48" r="43" fill="none" stroke="url(#logo-ring)" strokeWidth="2" opacity="0.5" />

      {/* rotating dashed ring - the 'motion' of the sights */}
      <g className="logo-spin">
        <circle cx="48" cy="48" r="40" fill="none" stroke="url(#logo-ring)" strokeWidth="3" strokeDasharray="10 7" strokeLinecap="round" />
      </g>

      {/* solid mid ring + faint inner ring */}
      <circle cx="48" cy="48" r="30" fill="none" stroke="url(#logo-ring)" strokeWidth="4" />
      <circle cx="48" cy="48" r="20" fill="none" stroke="#9f1239" strokeWidth="2" opacity="0.8" />

      {/* crosshair ticks (N/E/S/W) */}
      <g stroke="url(#logo-ring)" strokeWidth="3" strokeLinecap="round">
        <line x1="48" y1="2" x2="48" y2="10" />
        <line x1="48" y1="86" x2="48" y2="94" />
        <line x1="2" y1="48" x2="10" y2="48" />
        <line x1="86" y1="48" x2="94" y2="48" />
      </g>

      {/* bullseye */}
      <circle cx="48" cy="48" r="9" fill="url(#logo-bullseye)" />
      <circle cx="45.5" cy="45.5" r="2.2" fill="#ffe4e6" opacity="0.9" />
    </svg>
  );
}
