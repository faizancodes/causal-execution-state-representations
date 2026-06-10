import React from "react";
import {
  AbsoluteFill,
  Easing,
  interpolate,
  spring,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { loadFont } from "@remotion/google-fonts/Inter";

const { fontFamily: INTER } = loadFont("normal", {
  weights: ["300", "500", "700"],
});
const MONO = 'Menlo, "SF Mono", Consolas, monospace';

const D = {
  bg: "#0a0a0a",
  s2: "#111111",
  b1: "#1a1a1a",
  b2: "#222222",
  b3: "#333333",
  white: "#ffffff",
  gray: "#a1a1a1",
  muted: "#666666",
  faint: "#555555",
  accent: "#00e4b4",
  error: "#ef4444",
};
const ease = Easing.bezier(0.16, 1, 0.3, 1);

// ---------------------------------------------------------------- timeline
const T = {
  coldEnd: 80,
  buildEnd: 210,
  readEnd: 340,
  observeEnd: 640,
  swap: 665, // beam-1 label x=4 -> x=2
  ans5: 705, // "answer: 5" chip appears
  orb1: 800, // flight start
  hit1: 880, // impact
  flip: 910, // answer chip 5 -> 7
  reset: 1080, // answer chip back to 5
  orb2: 1110,
  hit2: 1190,
  interveneEnd: 1300,
  traceEnd: 1680,
  verdictEnd: 1880,
  end: 2270,
};

// ---------------------------------------------------------------- geometry
const PLANES = 8; // condensed view of 48 layers
const GEO = {
  X: 430, // left edge of plane front
  W: 980, // plane width
  SK: 165, // isometric skew x (depth)
  SD: 90, // isometric skew y (depth)
  Y0: 868, // front-edge y of bottom plane
  LH: 62, // vertical gap between planes
};
const BEAMS = [
  { key: "line1", label: "x = 4" },
  { key: "line2", label: "x = x + 2" },
  { key: "line3", label: "x = x + 1" },
  { key: "answer", label: "Answer:" },
] as const;

const beamX = (j: number) => GEO.X + GEO.SK / 2 + (j + 0.5) * (GEO.W / 4);
const planeY = (i: number) => GEO.Y0 - i * GEO.LH; // front edge
const nodeY = (i: number) => planeY(i) - GEO.SD / 2;

// ---------------------------------------------------------------- real data
// resampled to 8 planes from the 11-layer measurements (Qwen3-30B depth-2)
const RESCUE: Record<string, number[]> = {
  line1: [1.0, 0.97, 0.7, 0.5, 0.4, 0.05, 0, 0],
  line2: [0, 0.005, 0.04, 0.12, 0.07, 0.01, 0, 0],
  line3: [0, 0.01, 0.02, 0.02, 0.01, 0, 0, 0],
  answer: [0, 0, 0, 0, 0, 0, 0.36, 0.94],
};
const PROBE: Record<string, number[]> = {
  line1: [1, 1, 0.95, 0.9, 0.85, 0.78, 0.7, 0.65],
  line2: [0.08, 0.25, 0.45, 0.62, 0.75, 0.82, 0.78, 0.7],
  line3: [0.05, 0.12, 0.25, 0.38, 0.5, 0.6, 0.66, 0.7],
  answer: [0, 0, 0, 0, 0, 0.08, 0.35, 0.78],
};

// ---------------------------------------------------------------- helpers
const MicroLabel: React.FC<{
  children: React.ReactNode;
  color?: string;
  style?: React.CSSProperties;
}> = ({ children, color = D.muted, style }) => (
  <div
    style={{
      fontSize: 22,
      fontWeight: 700,
      letterSpacing: "0.12em",
      textTransform: "uppercase",
      color,
      fontFamily: INTER,
      ...style,
    }}
  >
    {children}
  </div>
);

const Chip: React.FC<{
  at: number;
  x: number;
  y: number;
  text: string;
  tone?: "accent" | "neutral" | "dead";
  until?: number;
}> = ({ at, x, y, text, tone = "accent", until }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const s = spring({ frame: frame - at, fps, config: { damping: 14, mass: 0.6 } });
  if (frame < at) return null;
  if (until !== undefined && frame > until + 20) return null;
  const fade =
    until === undefined
      ? 1
      : interpolate(frame, [until, until + 20], [1, 0], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
        });
  const color = tone === "accent" ? D.accent : tone === "dead" ? D.error : D.gray;
  return (
    <div
      style={{
        position: "absolute",
        left: x,
        top: y,
        opacity: fade,
        transform: `translateX(-50%) scale(${s})`,
        backgroundColor: D.b1,
        border: `1px solid ${
          tone === "accent"
            ? "rgba(0,228,180,0.4)"
            : tone === "dead"
              ? "rgba(239,68,68,0.35)"
              : D.b3
        }`,
        borderRadius: 4,
        padding: "10px 18px",
        fontSize: 24,
        fontWeight: 700,
        letterSpacing: "0.05em",
        textTransform: "uppercase",
        color,
        fontFamily: MONO,
        whiteSpace: "nowrap",
      }}
    >
      {text}
    </div>
  );
};

// intensity of beam j at plane i for the current frame
const useIntensity = (frame: number) => {
  return (key: string, i: number): number => {
    // reading pulse
    const order = { line1: 0, line2: 1, line3: 2, answer: 3 }[key]!;
    const pulsePos = interpolate(
      frame,
      [T.buildEnd + order * 26, T.buildEnd + order * 26 + 70],
      [-1, PLANES + 1],
      { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
    );
    const pulse = Math.max(0, 1 - Math.abs(pulsePos - i) * 0.9) * 0.8;

    // observe: notes glow
    const obsStart = T.readEnd + 30 + order * 50;
    const obs =
      interpolate(frame, [obsStart, obsStart + 50], [0, 1], {
        extrapolateLeft: "clamp",
        extrapolateRight: "clamp",
        easing: ease,
      }) *
      PROBE[key][i] *
      interpolate(frame, [T.observeEnd, T.observeEnd + 50], [1, 0.15], {
        extrapolateLeft: "clamp",
        extrapolateRight: "clamp",
      });

    // intervene: rescue overlays
    let rescue = 0;
    if (frame >= T.hit1 && (key === "line1" || key === "answer")) {
      const sweep = interpolate(frame, [T.hit1 + i * 5, T.hit1 + 25 + i * 5], [0, 1], {
        extrapolateLeft: "clamp",
        extrapolateRight: "clamp",
        easing: ease,
      });
      rescue = RESCUE[key][i] * sweep;
      if (key === "answer" && frame >= T.reset) rescue *= 0.35;
    }
    if (frame >= T.hit2 && key === "line2") {
      const sweep = interpolate(frame, [T.hit2 + i * 5, T.hit2 + 25 + i * 5], [0, 1], {
        extrapolateLeft: "clamp",
        extrapolateRight: "clamp",
        easing: ease,
      });
      rescue = Math.max(rescue, RESCUE.line2[i] * sweep);
    }

    const dim = interpolate(frame, [T.traceEnd, T.traceEnd + 40], [1, 0.25], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });

    return Math.min(1, Math.max(pulse * (frame < T.readEnd + 50 ? 1 : 0), obs, rescue)) * dim;
  };
};

// ---------------------------------------------------------------- stack svg
const Stack: React.FC = () => {
  const frame = useCurrentFrame();
  const intensity = useIntensity(frame);

  const planes = [];
  for (let i = PLANES - 1; i >= 0; i--) {
    const appear = T.coldEnd + i * 12;
    const t = interpolate(frame, [appear, appear + 26], [0, 1], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
      easing: ease,
    });
    const y = planeY(i) + (1 - t) * 26;
    const pts = `${GEO.X},${y} ${GEO.X + GEO.W},${y} ${GEO.X + GEO.W + GEO.SK},${y - GEO.SD} ${GEO.X + GEO.SK},${y - GEO.SD}`;
    // plane activity tint = max beam intensity on it
    const act = Math.max(...BEAMS.map((b) => intensity(b.key, i)));
    planes.push(
      <g key={i} opacity={t}>
        <polygon
          points={pts}
          fill={D.s2}
          stroke={D.b2}
          strokeWidth={1.5}
          fillOpacity={0.92}
        />
        <polygon points={pts} fill={D.accent} opacity={act * 0.1} />
      </g>
    );
  }

  const beams = BEAMS.map((b, j) => {
    const x = beamX(j);
    const tBeam = interpolate(frame, [T.coldEnd + 100, T.coldEnd + 150], [0, 1], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });
    const yBot = nodeY(0);
    const yTop = nodeY(PLANES - 1);
    return (
      <g key={b.key} opacity={tBeam}>
        <line
          x1={x}
          y1={yBot}
          x2={x}
          y2={yBot + (yTop - yBot) * tBeam}
          stroke={b.key === "answer" ? "rgba(0,228,180,0.35)" : "#2a2a2a"}
          strokeWidth={2.5}
        />
        {Array.from({ length: PLANES }, (_, i) => {
          const a = intensity(b.key, i);
          return (
            <g key={i}>
              <circle cx={x} cy={nodeY(i)} r={22} fill={D.accent} opacity={a * a * 0.3} />
              <circle
                cx={x}
                cy={nodeY(i)}
                r={9}
                fill={a > 0.08 ? D.accent : "#1f1f1f"}
                opacity={a > 0.08 ? 0.2 + 0.8 * a : 1}
                stroke={D.b3}
                strokeWidth={a > 0.08 ? 0 : 1}
              />
            </g>
          );
        })}
      </g>
    );
  });

  return (
    <svg
      width={1920}
      height={1080}
      viewBox="0 0 1920 1080"
      style={{ position: "absolute", inset: 0 }}
    >
      {planes}
      {beams}
    </svg>
  );
};

// ---------------------------------------------------------------- orbs
const Orb: React.FC<{ start: number; hit: number; targetBeam: number; dead?: boolean }> = ({
  start,
  hit,
  targetBeam,
  dead,
}) => {
  const frame = useCurrentFrame();
  if (frame < start - 25) return null;
  const tx = beamX(targetBeam);
  const ty = nodeY(1);
  const sx = 215;
  const sy = 640;
  const t = interpolate(frame, [start, hit], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.inOut(Easing.quad),
  });
  // quadratic bezier flight
  const mx = (sx + tx) / 2;
  const my = Math.min(sy, ty) - 200;
  const x = (1 - t) * (1 - t) * sx + 2 * (1 - t) * t * mx + t * t * tx;
  const y = (1 - t) * (1 - t) * sy + 2 * (1 - t) * t * my + t * t * ty;

  const ripple = interpolate(frame, [hit, hit + 30], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <svg
      width={1920}
      height={1080}
      viewBox="0 0 1920 1080"
      style={{ position: "absolute", inset: 0 }}
    >
      {frame <= hit ? (
        <>
          <circle cx={x} cy={y} r={26} fill={D.accent} opacity={0.25} />
          <circle cx={x} cy={y} r={13} fill={D.accent} />
        </>
      ) : null}
      {frame > hit && ripple < 1 ? (
        <circle
          cx={tx}
          cy={ty}
          r={14 + ripple * (dead ? 34 : 70)}
          fill="none"
          stroke={dead ? D.error : D.accent}
          strokeWidth={3}
          opacity={1 - ripple}
        />
      ) : null}
    </svg>
  );
};

const DonorCard: React.FC = () => {
  const frame = useCurrentFrame();
  if (frame < T.orb1 - 50 || frame > T.interveneEnd + 20) return null;
  const t = interpolate(frame, [T.orb1 - 50, T.orb1 - 25], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: ease,
  });
  const fade = interpolate(frame, [T.interveneEnd, T.interveneEnd + 20], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return (
    <div
      style={{
        position: "absolute",
        left: 78,
        top: 555,
        opacity: t * fade,
        backgroundColor: D.s2,
        border: `1px solid rgba(0,228,180,0.35)`,
        borderRadius: 4,
        padding: "20px 26px",
        width: 290,
      }}
    >
      <MicroLabel color={D.accent}>memory saved from</MicroLabel>
      <div
        style={{
          fontFamily: MONO,
          fontSize: 30,
          color: D.white,
          marginTop: 12,
        }}
      >
        run A: x = 4
      </div>
      <div
        style={{
          fontFamily: INTER,
          fontSize: 24,
          color: D.muted,
          marginTop: 8,
        }}
      >
        its answer was 7
      </div>
    </div>
  );
};

// answer status chip at the top of the Answer beam: 5 -> 7 -> 5
const AnswerStatus: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  if (frame < T.ans5 || frame > T.traceEnd + 20) return null;
  const appear = spring({ frame: frame - T.ans5, fps, config: { damping: 14 } });
  const flipped = frame >= T.flip && frame < T.reset;
  const flipPop = spring({
    frame: frame - (flipped ? T.flip : T.reset),
    fps,
    config: { damping: 10, mass: 0.5 },
  });
  const scale = frame >= T.flip ? 0.9 + 0.1 * flipPop : appear;
  const value = flipped ? "7" : "5";
  const accent = flipped;
  const fade = interpolate(frame, [T.traceEnd, T.traceEnd + 20], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  let tag: { text: string; dead: boolean } | null = null;
  if (frame >= T.flip + 30 && frame < T.reset) {
    tag = { text: "effect 1.00 · as if it read x = 4", dead: false };
  } else if (frame >= T.hit2 + 30) {
    tag = { text: "effect 0.12 · notes ignored", dead: true };
  }

  return (
    <div style={{ opacity: fade }}>
      <div
        style={{
          position: "absolute",
          left: beamX(3),
          top: nodeY(PLANES - 1) - 118,
          transform: `translateX(-50%) scale(${scale})`,
          backgroundColor: accent ? "rgba(0,228,180,0.12)" : D.b1,
          border: `1.5px solid ${accent ? D.accent : D.b3}`,
          borderRadius: 4,
          padding: "12px 26px",
          fontFamily: MONO,
          fontSize: 34,
          fontWeight: 700,
          color: accent ? D.accent : D.gray,
          whiteSpace: "nowrap",
        }}
      >
        answer: {value}
      </div>
      {tag ? (
        <div
          style={{
            position: "absolute",
            left: beamX(3) - 40,
            top: nodeY(PLANES - 1) - 178,
            transform: "translateX(-50%)",
            backgroundColor: D.b1,
            border: `1px solid ${tag.dead ? "rgba(239,68,68,0.35)" : "rgba(0,228,180,0.4)"}`,
            borderRadius: 4,
            padding: "8px 16px",
            fontFamily: MONO,
            fontSize: 22,
            fontWeight: 700,
            letterSpacing: "0.05em",
            textTransform: "uppercase",
            color: tag.dead ? D.error : D.accent,
            whiteSpace: "nowrap",
          }}
        >
          {tag.text}
        </div>
      ) : null}
    </div>
  );
};

// ---------------------------------------------------------------- trace path
const TracePath: React.FC = () => {
  const frame = useCurrentFrame();
  if (frame < T.interveneEnd + 30) return null;
  const t = interpolate(frame, [T.interveneEnd + 30, T.interveneEnd + 170], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.inOut(Easing.cubic),
  });
  const x1 = beamX(0);
  const xa = beamX(3);
  const d = `M ${x1} ${nodeY(0) + 30} L ${x1} ${nodeY(4)} C ${x1 + 260} ${nodeY(5) - 40}, ${xa - 260} ${nodeY(6) + 40}, ${xa} ${nodeY(6)} L ${xa} ${nodeY(7) - 26}`;
  const len = 1600;
  const dim = interpolate(frame, [T.traceEnd, T.traceEnd + 40], [1, 0.3], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return (
    <svg
      width={1920}
      height={1080}
      viewBox="0 0 1920 1080"
      style={{ position: "absolute", inset: 0, opacity: dim }}
    >
      <path
        d={d}
        stroke={D.accent}
        strokeWidth={7}
        fill="none"
        strokeLinecap="round"
        strokeDasharray={len}
        strokeDashoffset={len * (1 - t)}
      />
      {t > 0.97 ? (
        <circle cx={xa} cy={nodeY(7) - 26} r={12} fill={D.accent} />
      ) : null}
    </svg>
  );
};

// ---------------------------------------------------------------- captions
const CaptionBar: React.FC = () => {
  const frame = useCurrentFrame();
  const captions = [
    {
      from: T.coldEnd + 30,
      to: T.observeEnd,
      phase: "01 / observe",
      text: (
        <>
          As it reads, each layer writes <span style={{ color: D.accent }}>notes</span>
          : the running total appears, level by level.
        </>
      ),
    },
    {
      from: T.observeEnd,
      to: T.orb1 - 50,
      phase: "02 / intervene",
      text: (
        <>
          New run: the program now starts with{" "}
          <span style={{ color: D.white, fontFamily: MONO }}>x = 2</span>. It
          answers <span style={{ color: D.accent }}>5</span>.
        </>
      ),
    },
    {
      from: T.orb1 - 50,
      to: T.flip - 10,
      phase: "02 / intervene",
      text: (
        <>
          Take the memory it had while reading{" "}
          <span style={{ color: D.accent, fontFamily: MONO }}>x = 4</span>, and
          inject it.
        </>
      ),
    },
    {
      from: T.flip - 10,
      to: T.reset - 10,
      phase: "02 / intervene",
      text: (
        <>
          It now answers <span style={{ color: D.accent }}>7</span>, the other
          program's answer. That memory was{" "}
          <span style={{ color: D.accent }}>used</span>.
        </>
      ),
    },
    {
      from: T.reset - 10,
      to: T.interveneEnd,
      phase: "02 / intervene",
      text: (
        <>
          Same injection, but with the{" "}
          <span style={{ color: D.error }}>notes</span> (the running total).
          Nothing. Still 5.
        </>
      ),
    },
    {
      from: T.interveneEnd,
      to: T.traceEnd,
      phase: "03 / trace",
      text: (
        <>
          The answer is rebuilt <span style={{ color: D.accent }}>near the top, from
          the raw numbers</span>. The notes go unread.
        </>
      ),
    },
  ];
  const cur = captions.find((c) => frame >= c.from && frame < c.to);
  if (!cur) return null;
  const t = interpolate(frame, [cur.from, cur.from + 22], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: ease,
  });
  return (
    <div
      style={{
        position: "absolute",
        left: 90,
        top: 78,
        width: 1280,
        opacity: t,
        transform: `translateY(${(1 - t) * 16}px)`,
      }}
    >
      <MicroLabel color={D.accent}>{cur.phase}</MicroLabel>
      <div
        style={{
          fontSize: 50,
          fontWeight: 300,
          letterSpacing: "-0.02em",
          lineHeight: 1.18,
          color: D.white,
          marginTop: 14,
          fontFamily: INTER,
        }}
      >
        {cur.text}
      </div>
    </div>
  );
};

// ---------------------------------------------------------------- verdict
const VerdictOverlay: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  if (frame < T.traceEnd || frame > T.verdictEnd + 30) return null;
  const s = spring({ frame: frame - T.traceEnd, fps, config: { damping: 16 } });
  const fadeOut = interpolate(frame, [T.verdictEnd, T.verdictEnd + 25], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return (
    <AbsoluteFill style={{ justifyContent: "center", alignItems: "center", opacity: fadeOut }}>
      <div
        style={{
          transform: `scale(${0.92 + s * 0.08})`,
          opacity: s,
          backgroundColor: D.s2,
          border: `1px solid #2a2a2a`,
          borderRadius: 8,
          padding: "70px 110px",
          textAlign: "center",
          boxShadow: "0 0 30px rgba(0,228,180,0.08), 0 0 60px rgba(0,228,180,0.04)",
        }}
      >
        <div
          style={{
            fontSize: 84,
            fontWeight: 300,
            letterSpacing: "-0.02em",
            color: D.white,
            fontFamily: INTER,
          }}
        >
          Readable <span style={{ color: D.error }}>≠</span>{" "}
          <span style={{ color: D.accent }}>Used</span>
        </div>
        <div
          style={{
            fontSize: 32,
            color: D.gray,
            marginTop: 30,
            fontWeight: 300,
            fontFamily: INTER,
          }}
        >
          The model writes a perfect execution trace, and never reads it.
        </div>
      </div>
    </AbsoluteFill>
  );
};

const IMPLICATIONS = [
  {
    head: "What an LLM knows is not what it uses.",
    body: "A model can carry accurate knowledge inside it and still ignore it when answering. We cannot judge an AI by looking inside it, only by testing it.",
  },
  {
    head: "Each word is one quick, shallow calculation.",
    body: "An LLM does not build up thoughts as it reads. Every answer is a single fixed-size computation, and bigger models did not change that.",
  },
  {
    head: "An LLM's real thinking happens on the page.",
    body: "Text is the only memory these models truly use. That is why reasoning models write long chains of thought before they answer.",
  },
];

const ImplicationsScene: React.FC = () => {
  const frame = useCurrentFrame();
  if (frame < T.verdictEnd + 10) return null;
  const bg = interpolate(frame, [T.verdictEnd + 10, T.verdictEnd + 40], [0, 0.93], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const fadeOut = interpolate(frame, [T.end - 30, T.end], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return (
    <AbsoluteFill style={{ opacity: fadeOut }}>
      <AbsoluteFill style={{ backgroundColor: D.bg, opacity: bg }} />
      <div style={{ position: "absolute", left: 200, top: 170, width: 1520 }}>
        <MicroLabel color={D.accent}>04 / what this means</MicroLabel>
        {IMPLICATIONS.map((item, i) => {
          const at = T.verdictEnd + 50 + i * 85;
          const t = interpolate(frame, [at, at + 28], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
            easing: ease,
          });
          return (
            <div
              key={i}
              style={{
                display: "flex",
                gap: 38,
                marginTop: i === 0 ? 56 : 52,
                opacity: t,
                transform: `translateY(${(1 - t) * 18}px)`,
              }}
            >
              <div
                style={{
                  fontSize: 44,
                  fontWeight: 300,
                  color: D.accent,
                  fontFamily: INTER,
                  width: 56,
                }}
              >
                {i + 1}
              </div>
              <div style={{ width: 1380 }}>
                <div
                  style={{
                    fontSize: 44,
                    fontWeight: 500,
                    color: D.white,
                    fontFamily: INTER,
                    letterSpacing: "-0.02em",
                  }}
                >
                  {item.head}
                </div>
                <div
                  style={{
                    fontSize: 32,
                    fontWeight: 300,
                    color: D.gray,
                    fontFamily: INTER,
                    marginTop: 10,
                    lineHeight: 1.45,
                  }}
                >
                  {item.body}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};

const ColdOpen: React.FC = () => {
  const frame = useCurrentFrame();
  const opacity = interpolate(frame, [0, 18, T.coldEnd - 20, T.coldEnd], [0, 1, 1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
        textAlign: "center",
        opacity,
        padding: "0 220px",
      }}
    >
      <MicroLabel color={D.accent} style={{ marginBottom: 26 }}>
        mechanistic interpretability
      </MicroLabel>
      <div
        style={{
          fontSize: 72,
          fontWeight: 300,
          letterSpacing: "-0.02em",
          lineHeight: 1.12,
          fontFamily: INTER,
        }}
      >
        <span style={{ color: D.white }}>Inside a 30B model reading code.</span>
        <br />
        <span style={{ color: D.gray }}>Watch its layers light up.</span>
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------- master
export const MechViz: React.FC = () => {
  const frame = useCurrentFrame();
  return (
    <AbsoluteFill style={{ backgroundColor: D.bg, fontFamily: INTER }}>
      {frame >= T.coldEnd - 10 ? (
        <>
          <Stack />
          <TracePath />
          <Orb start={T.orb1} hit={T.hit1} targetBeam={0} />
          <Orb start={T.orb2} hit={T.hit2} targetBeam={1} dead />
          <DonorCard />
          <CaptionBar />

          {/* token labels under the stack; beam 1 swaps to x = 2 for run B */}
          {BEAMS.map((b, j) => {
            const swapT =
              j === 0
                ? interpolate(frame, [T.swap, T.swap + 25], [0, 1], {
                    extrapolateLeft: "clamp",
                    extrapolateRight: "clamp",
                  })
                : 0;
            const label = j === 0 && swapT > 0.5 ? "x = 2" : b.label;
            const flash = j === 0 ? Math.sin(Math.min(swapT, 1) * Math.PI) : 0;
            return (
              <div
                key={b.key}
                style={{
                  position: "absolute",
                  left: beamX(j),
                  top: GEO.Y0 + 34,
                  transform: "translateX(-50%)",
                  fontFamily: MONO,
                  fontSize: 30,
                  color:
                    b.key === "answer"
                      ? D.accent
                      : flash > 0.3
                        ? D.white
                        : D.gray,
                  opacity: interpolate(
                    frame,
                    [T.coldEnd + 60 + j * 10, T.coldEnd + 85 + j * 10],
                    [0, 1],
                    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
                  ),
                }}
              >
                {label}
              </div>
            );
          })}

          {/* axis + honesty labels */}
          <div style={{ position: "absolute", left: 230, top: nodeY(PLANES - 1) - 8 }}>
            <MicroLabel color={D.faint}>layer 47 ↑</MicroLabel>
          </div>
          <div style={{ position: "absolute", left: 230, top: nodeY(0) - 8 }}>
            <MicroLabel color={D.faint}>layer 0</MicroLabel>
          </div>
          <div style={{ position: "absolute", right: 90, bottom: 40, textAlign: "right" }}>
            <MicroLabel color={D.faint}>
              qwen3-coder-30b · 48 layers, condensed
            </MicroLabel>
          </div>

          {/* observe chips (real numbers), near the tops of their beams */}
          <Chip at={T.readEnd + 60} x={beamX(0)} y={nodeY(PLANES - 1) - 92} text="x=4 · 100%" until={T.observeEnd} />
          <Chip at={T.readEnd + 110} x={beamX(1)} y={nodeY(PLANES - 1) - 92} text="x=6 · 85%" until={T.observeEnd} />
          <Chip at={T.readEnd + 160} x={beamX(2)} y={nodeY(PLANES - 1) - 92} text="x=7 · 72%" until={T.observeEnd} />
          <Chip
            at={T.readEnd + 210}
            x={beamX(3) + 60}
            y={nodeY(PLANES - 1) - 152}
            text="7 · top layers only"
            tone="neutral"
            until={T.observeEnd}
          />

          <AnswerStatus />
          <VerdictOverlay />
          <ImplicationsScene />
        </>
      ) : null}
      <ColdOpen />
    </AbsoluteFill>
  );
};

export const MECH_DURATION = T.end;
