import React from "react";
import {
  AbsoluteFill,
  Easing,
  Sequence,
  interpolate,
  useCurrentFrame,
} from "remotion";

const C = {
  bg: "#0B1020",
  panel: "#151C2F",
  panelBorder: "#27314D",
  text: "#E8ECF4",
  muted: "#97A1B8",
  cyan: "#5EEAD4",
  amber: "#FBBF24",
  blue: "#7DAEFF",
  orange: "#FCA46B",
  green: "#6EE7A0",
  red: "#F87171",
};

const SANS =
  '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif';
const MONO = 'Menlo, "SF Mono", Consolas, monospace';

const ease = Easing.bezier(0.16, 1, 0.3, 1);

// Fades in (and slides up slightly) starting at `from` (frames, scene-relative), then stays.
const Reveal: React.FC<{
  from: number;
  children: React.ReactNode;
  style?: React.CSSProperties;
  slide?: number;
}> = ({ from, children, style, slide = 24 }) => {
  const frame = useCurrentFrame();
  const t = interpolate(frame, [from, from + 30], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: ease,
  });
  return (
    <div
      style={{
        opacity: t,
        transform: `translateY(${(1 - t) * slide}px)`,
        ...style,
      }}
    >
      {children}
    </div>
  );
};

const SceneShell: React.FC<{
  kicker?: string;
  title?: string;
  children: React.ReactNode;
}> = ({ kicker, title, children }) => (
  <AbsoluteFill
    style={{
      backgroundColor: C.bg,
      fontFamily: SANS,
      color: C.text,
      padding: "70px 110px",
    }}
  >
    {kicker ? (
      <Reveal from={0}>
        <div
          style={{
            fontSize: 30,
            letterSpacing: 5,
            color: C.cyan,
            textTransform: "uppercase",
            fontWeight: 700,
          }}
        >
          {kicker}
        </div>
      </Reveal>
    ) : null}
    {title ? (
      <Reveal from={10}>
        <div style={{ fontSize: 58, fontWeight: 800, marginTop: 14 }}>
          {title}
        </div>
      </Reveal>
    ) : null}
    {children}
  </AbsoluteFill>
);

const Card: React.FC<{
  children: React.ReactNode;
  style?: React.CSSProperties;
}> = ({ children, style }) => (
  <div
    style={{
      backgroundColor: C.panel,
      border: `2px solid ${C.panelBorder}`,
      borderRadius: 22,
      padding: "34px 42px",
      ...style,
    }}
  >
    {children}
  </div>
);

// ---------------------------------------------------------------- Scene 1
const TitleScene: React.FC = () => {
  const frame = useCurrentFrame();
  const glow = interpolate(frame, [0, 60], [0, 1], {
    extrapolateRight: "clamp",
    easing: ease,
  });
  return (
    <AbsoluteFill
      style={{
        backgroundColor: C.bg,
        fontFamily: SANS,
        color: C.text,
        justifyContent: "center",
        alignItems: "center",
        textAlign: "center",
        padding: "0 160px",
      }}
    >
      <Reveal from={10}>
        <div
          style={{
            fontSize: 84,
            fontWeight: 800,
            lineHeight: 1.15,
            textShadow: `0 0 ${40 * glow}px rgba(94,234,212,0.25)`,
          }}
        >
          Does an AI model run your code{" "}
          <span style={{ color: C.cyan }}>in its head?</span>
        </div>
      </Reveal>
      <Reveal from={90}>
        <div style={{ fontSize: 40, color: C.muted, marginTop: 50 }}>
          We looked inside two language models to find out.
        </div>
      </Reveal>
      <Reveal from={150}>
        <div style={{ fontSize: 30, color: C.muted, marginTop: 26 }}>
          Qwen3-Coder-30B &nbsp;·&nbsp; phi-4 &nbsp;·&nbsp; causal patching
          study
        </div>
      </Reveal>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------- Scene 2
const PROGRAM = [
  { code: "x = 4", note: "line 1 → x = 4", value: "4" },
  { code: "x = x + 2", note: "line 2 → x = 6", value: "6" },
  { code: "x = x + 1", note: "line 3 → x = 7", value: "7" },
  { code: "print(x)", note: "output → 7", value: "7" },
];
const LINE_AT = [60, 150, 240, 330];

const TaskScene: React.FC = () => {
  const frame = useCurrentFrame();
  return (
    <SceneShell kicker="Step 1" title="A tiny program with a known answer">
      <div style={{ display: "flex", gap: 70, marginTop: 60 }}>
        <Card style={{ width: 700 }}>
          <div style={{ fontFamily: MONO, fontSize: 46, lineHeight: 2.0 }}>
            {PROGRAM.map((line, i) => {
              const t = interpolate(
                frame,
                [LINE_AT[i], LINE_AT[i] + 25],
                [0, 1],
                {
                  extrapolateLeft: "clamp",
                  extrapolateRight: "clamp",
                  easing: ease,
                }
              );
              return (
                <div key={i} style={{ opacity: t, color: C.text }}>
                  <span style={{ color: C.muted, marginRight: 28 }}>
                    {i + 1}
                  </span>
                  {line.code}
                </div>
              );
            })}
          </div>
        </Card>
        <Card style={{ width: 620 }}>
          <div
            style={{
              fontSize: 30,
              color: C.muted,
              letterSpacing: 3,
              textTransform: "uppercase",
              fontWeight: 700,
              marginBottom: 24,
            }}
          >
            True state of x
          </div>
          {PROGRAM.map((line, i) => {
            const t = interpolate(
              frame,
              [LINE_AT[i] + 15, LINE_AT[i] + 40],
              [0, 1],
              {
                extrapolateLeft: "clamp",
                extrapolateRight: "clamp",
                easing: ease,
              }
            );
            return (
              <div
                key={i}
                style={{
                  opacity: t,
                  fontSize: 42,
                  lineHeight: 2.1,
                  color: i === 3 ? C.amber : C.cyan,
                  fontFamily: MONO,
                }}
              >
                {line.note}
              </div>
            );
          })}
        </Card>
      </div>
      <Reveal from={430}>
        <Card
          style={{
            marginTop: 56,
            borderColor: C.amber,
            width: 1390,
          }}
        >
          <div style={{ fontSize: 42, lineHeight: 1.5 }}>
            The answer <span style={{ color: C.amber, fontWeight: 800 }}>7</span>{" "}
            never appears in the text. The model has to{" "}
            <span style={{ color: C.amber, fontWeight: 800 }}>compute</span> it
            — and it does, answering correctly{" "}
            <span style={{ fontWeight: 800 }}>85% of the time</span>.
          </div>
        </Card>
      </Reveal>
    </SceneShell>
  );
};

// ---------------------------------------------------------------- Scene 3
const PROBE_CELLS = [
  { at: 250, row: 0, col: 0, ok: true, label: '"x is 4" — 100% readable' },
  { at: 340, row: 0, col: 1, ok: false, label: "unreadable (chance level)" },
  { at: 430, row: 1, col: 0, ok: true, label: '"x is 6" — 85% readable' },
  { at: 520, row: 1, col: 1, ok: false, label: "STILL unreadable" },
  { at: 610, row: 2, col: 0, ok: true, label: '"x is 7" — readable' },
  { at: 670, row: 2, col: 1, ok: true, label: "NOW readable (72%)" },
];

const ProbeScene: React.FC = () => {
  const frame = useCurrentFrame();
  const rows = ["after line 1", "after line 2", "after line 3"];
  return (
    <SceneShell kicker="Step 2" title="Reading the model's mind">
      <Reveal from={40}>
        <div
          style={{
            fontSize: 38,
            color: C.muted,
            marginTop: 30,
            lineHeight: 1.5,
            width: 1500,
          }}
        >
          Freeze the model mid-reading. Train a simple decoder to read values
          out of its internal activations — like checking the notes it writes
          to itself.
        </div>
      </Reveal>
      <Reveal from={160}>
        <div style={{ marginTop: 50 }}>
          <div style={{ display: "flex", gap: 26, marginBottom: 18 }}>
            <div style={{ width: 330 }} />
            <div
              style={{
                width: 560,
                fontSize: 32,
                fontWeight: 800,
                color: C.cyan,
                textAlign: "center",
              }}
            >
              running value of x
            </div>
            <div
              style={{
                width: 560,
                fontSize: 32,
                fontWeight: 800,
                color: C.amber,
                textAlign: "center",
              }}
            >
              final answer (7)
            </div>
          </div>
          {rows.map((row, r) => (
            <div
              key={r}
              style={{ display: "flex", gap: 26, marginBottom: 22 }}
            >
              <div
                style={{
                  width: 330,
                  fontSize: 34,
                  fontFamily: MONO,
                  color: C.muted,
                  display: "flex",
                  alignItems: "center",
                }}
              >
                {row}
              </div>
              {[0, 1].map((col) => {
                const cell = PROBE_CELLS.find(
                  (x) => x.row === r && x.col === col
                )!;
                const t = interpolate(
                  frame,
                  [cell.at, cell.at + 25],
                  [0, 1],
                  {
                    extrapolateLeft: "clamp",
                    extrapolateRight: "clamp",
                    easing: ease,
                  }
                );
                return (
                  <div
                    key={col}
                    style={{
                      width: 560,
                      opacity: t,
                      backgroundColor: cell.ok ? "#10301F" : "#2A1B22",
                      border: `2px solid ${cell.ok ? C.green : C.red}`,
                      borderRadius: 16,
                      padding: "22px 28px",
                      fontSize: 32,
                      display: "flex",
                      alignItems: "center",
                      gap: 18,
                    }}
                  >
                    <span
                      style={{
                        fontSize: 40,
                        color: cell.ok ? C.green : C.red,
                        fontWeight: 800,
                      }}
                    >
                      {cell.ok ? "✓" : "✗"}
                    </span>
                    {cell.label}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </Reveal>
      <Reveal from={760}>
        <Card
          style={{
            marginTop: 20,
            borderColor: C.cyan,
            width: 1500,
            padding: "24px 38px",
          }}
        >
          <div style={{ fontSize: 38, lineHeight: 1.45 }}>
            The notes update at{" "}
            <span style={{ color: C.cyan, fontWeight: 800 }}>
              exactly the right lines
            </span>{" "}
            — and the answer is absent until it is computable. A genuine
            execution trace.
          </div>
        </Card>
      </Reveal>
    </SceneShell>
  );
};

// ---------------------------------------------------------------- Scene 4
const PATCH_RESULTS = [
  {
    at: 330,
    site: "Transplant the LINE-1 state (the starting number)",
    result: "The answer flips to Program A's — the model re-runs BOTH additions.",
    score: "effect ≈ 1.00",
    good: true,
  },
  {
    at: 640,
    site: "Transplant the LINE-2 state (the running total — 85% readable!)",
    result: "Almost nothing happens. The note is there… but barely used.",
    score: "effect ≈ 0.05 – 0.24",
    good: false,
  },
  {
    at: 950,
    site: "Transplant the LINE-3 state (a value EQUAL to the answer)",
    result: "Nothing happens at all. The model never reads its own final note.",
    score: "effect ≈ 0.02",
    good: false,
  },
];

const PatchScene: React.FC = () => {
  return (
    <SceneShell kicker="Step 3" title="The transplant test">
      <Reveal from={40}>
        <div
          style={{
            fontSize: 38,
            color: C.muted,
            marginTop: 30,
            lineHeight: 1.5,
            width: 1560,
          }}
        >
          Copy a piece of internal state from one reading into another. If the
          answer changes, the model truly <b style={{ color: C.text }}>uses</b>{" "}
          that state — notes it merely wrote down won't move anything.
        </div>
      </Reveal>
      <Reveal from={150}>
        <div style={{ display: "flex", gap: 50, marginTop: 44 }}>
          <Card style={{ borderColor: C.blue, width: 560 }}>
            <div style={{ fontSize: 30, color: C.blue, fontWeight: 800 }}>
              PROGRAM A
            </div>
            <div
              style={{
                fontFamily: MONO,
                fontSize: 34,
                marginTop: 12,
                lineHeight: 1.7,
              }}
            >
              x = 4 → +2 → +1
            </div>
            <div style={{ fontSize: 32, color: C.muted }}>answer: 7</div>
          </Card>
          <div
            style={{
              fontSize: 60,
              display: "flex",
              alignItems: "center",
              color: C.cyan,
            }}
          >
            ⇒
          </div>
          <Card style={{ borderColor: C.orange, width: 560 }}>
            <div style={{ fontSize: 30, color: C.orange, fontWeight: 800 }}>
              PROGRAM B
            </div>
            <div
              style={{
                fontFamily: MONO,
                fontSize: 34,
                marginTop: 12,
                lineHeight: 1.7,
              }}
            >
              x = 2 → +2 → +1
            </div>
            <div style={{ fontSize: 32, color: C.muted }}>answer: 5</div>
          </Card>
        </div>
      </Reveal>
      {PATCH_RESULTS.map((r, i) => (
        <Reveal from={r.at} key={i}>
          <div
            style={{
              display: "flex",
              gap: 34,
              marginTop: i === 0 ? 48 : 26,
              alignItems: "center",
            }}
          >
            <div
              style={{
                width: 870,
                fontSize: 33,
                lineHeight: 1.4,
              }}
            >
              {r.site}
            </div>
            <div
              style={{
                width: 250,
                fontSize: 32,
                fontWeight: 800,
                fontFamily: MONO,
                color: r.good ? C.green : C.red,
                textAlign: "center",
              }}
            >
              {r.score}
            </div>
            <div
              style={{
                width: 480,
                fontSize: 29,
                lineHeight: 1.4,
                color: r.good ? C.green : C.muted,
              }}
            >
              {r.result}
            </div>
          </div>
        </Reveal>
      ))}
    </SceneShell>
  );
};

// ---------------------------------------------------------------- Scene 5
const VerdictScene: React.FC = () => (
  <AbsoluteFill
    style={{
      backgroundColor: C.bg,
      fontFamily: SANS,
      color: C.text,
      justifyContent: "center",
      alignItems: "center",
      textAlign: "center",
      padding: "0 200px",
    }}
  >
    <Reveal from={40}>
      <div style={{ fontSize: 66, fontWeight: 800, lineHeight: 1.3 }}>
        The model writes{" "}
        <span style={{ color: C.cyan }}>correct notes in the margin</span>…
      </div>
    </Reveal>
    <Reveal from={230}>
      <div
        style={{
          fontSize: 66,
          fontWeight: 800,
          lineHeight: 1.3,
          marginTop: 50,
        }}
      >
        …then <span style={{ color: C.red }}>ignores them</span> and recomputes
        the answer from the original numbers.
      </div>
    </Reveal>
    <Reveal from={430}>
      <div
        style={{
          marginTop: 80,
          fontSize: 46,
          fontWeight: 800,
          color: C.amber,
          border: `3px solid ${C.amber}`,
          borderRadius: 20,
          padding: "24px 60px",
        }}
      >
        Readable ≠ Used
      </div>
    </Reveal>
  </AbsoluteFill>
);

// ---------------------------------------------------------------- Scene 6
const ModelCard: React.FC<{
  name: string;
  sub: string;
  color: string;
  rows: [string, string][];
}> = ({ name, sub, color, rows }) => (
  <Card style={{ width: 760, borderColor: color }}>
    <div style={{ fontSize: 42, fontWeight: 800, color }}>{name}</div>
    <div style={{ fontSize: 28, color: C.muted, marginTop: 6 }}>{sub}</div>
    <div style={{ marginTop: 28 }}>
      {rows.map(([k, v], i) => (
        <div
          key={i}
          style={{
            display: "flex",
            justifyContent: "space-between",
            fontSize: 31,
            lineHeight: 1.9,
          }}
        >
          <span style={{ color: C.muted }}>{k}</span>
          <span style={{ fontFamily: MONO, fontWeight: 700 }}>{v}</span>
        </div>
      ))}
    </div>
  </Card>
);

const ReplicationScene: React.FC = () => (
  <SceneShell kicker="Step 4" title="Not a one-model quirk">
    <div style={{ display: "flex", gap: 60, marginTop: 60 }}>
      <Reveal from={60}>
        <ModelCard
          name="Qwen3-Coder 30B"
          sub="Alibaba · mixture-of-experts · 48 layers"
          color={C.blue}
          rows={[
            ["notes readable", "85%"],
            ["notes actually used", "≈ 0.12"],
            ["recompute from inputs", "≈ 1.00"],
          ]}
        />
      </Reveal>
      <Reveal from={160}>
        <ModelCard
          name="phi-4 14B"
          sub="Microsoft · dense · 40 layers"
          color={C.orange}
          rows={[
            ["notes readable", "80%"],
            ["notes actually used", "≈ 0.05"],
            ["recompute from inputs", "≈ 1.00"],
          ]}
        />
      </Reveal>
    </div>
    <Reveal from={360}>
      <Card style={{ marginTop: 60, borderColor: C.cyan, width: 1580 }}>
        <div style={{ fontSize: 42, lineHeight: 1.5 }}>
          Different labs. Different designs. Different sizes.{" "}
          <span style={{ color: C.cyan, fontWeight: 800 }}>
            The same mechanism
          </span>{" "}
          — even the internal hand-off happens at the same relative depth in
          both networks.
        </div>
      </Card>
    </Reveal>
  </SceneShell>
);

// ---------------------------------------------------------------- Scene 7
const WHY = [
  {
    at: 60,
    head: "Reading minds isn't enough.",
    body: "Information being decodable inside a model doesn't mean the model uses it. Causal tests are required.",
  },
  {
    at: 250,
    head: "Models compute late, from raw inputs.",
    body: "That budget is small — one step is easy, two strain it, harder math collapses. A real limit of a single forward pass.",
  },
  {
    at: 440,
    head: "This is why chain-of-thought works.",
    body: "Steps written out as text become inputs — the one kind of memory these models demonstrably use.",
  },
];

const WhyScene: React.FC = () => (
  <SceneShell kicker="Step 5" title="Why this matters">
    <div style={{ marginTop: 50 }}>
      {WHY.map((w, i) => (
        <Reveal from={w.at} key={i}>
          <div style={{ display: "flex", gap: 36, marginBottom: 48 }}>
            <div
              style={{
                fontSize: 50,
                color: C.cyan,
                fontWeight: 800,
                width: 64,
              }}
            >
              {i + 1}
            </div>
            <div style={{ width: 1450 }}>
              <div style={{ fontSize: 44, fontWeight: 800 }}>{w.head}</div>
              <div
                style={{
                  fontSize: 36,
                  color: C.muted,
                  marginTop: 10,
                  lineHeight: 1.5,
                }}
              >
                {w.body}
              </div>
            </div>
          </div>
        </Reveal>
      ))}
    </div>
  </SceneShell>
);

// ---------------------------------------------------------------- Scene 8
const OutroScene: React.FC = () => (
  <AbsoluteFill
    style={{
      backgroundColor: C.bg,
      fontFamily: SANS,
      color: C.text,
      justifyContent: "center",
      alignItems: "center",
      textAlign: "center",
    }}
  >
    <Reveal from={20}>
      <div style={{ fontSize: 62, fontWeight: 800 }}>
        It runs the program in its head —
      </div>
    </Reveal>
    <Reveal from={110}>
      <div style={{ fontSize: 62, fontWeight: 800, color: C.cyan, marginTop: 20 }}>
        then doesn't trust its own notes.
      </div>
    </Reveal>
    <Reveal from={200}>
      <div style={{ fontSize: 28, color: C.muted, marginTop: 70 }}>
        Causal Execution-State Representations · Qwen3-Coder-30B &amp; phi-4 ·
        June 2026
      </div>
    </Reveal>
  </AbsoluteFill>
);

// ---------------------------------------------------------------- Master
const SCENES: { component: React.FC; duration: number }[] = [
  { component: TitleScene, duration: 240 },
  { component: TaskScene, duration: 600 },
  { component: ProbeScene, duration: 900 },
  { component: PatchScene, duration: 1230 },
  { component: VerdictScene, duration: 600 },
  { component: ReplicationScene, duration: 600 },
  { component: WhyScene, duration: 660 },
  { component: OutroScene, duration: 240 },
];

export const TOTAL_DURATION = SCENES.reduce((acc, s) => acc + s.duration, 0);

const SceneFade: React.FC<{ duration: number; children: React.ReactNode }> = ({
  duration,
  children,
}) => {
  const frame = useCurrentFrame();
  const opacity = interpolate(
    frame,
    [0, 15, duration - 15, duration],
    [0, 1, 1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );
  return <AbsoluteFill style={{ opacity }}>{children}</AbsoluteFill>;
};

export const ExplainerVideo: React.FC = () => {
  let offset = 0;
  return (
    <AbsoluteFill style={{ backgroundColor: C.bg }}>
      {SCENES.map((scene, i) => {
        const from = offset;
        offset += scene.duration;
        const Comp = scene.component;
        return (
          <Sequence key={i} from={from} durationInFrames={scene.duration}>
            <SceneFade duration={scene.duration}>
              <Comp />
            </SceneFade>
          </Sequence>
        );
      })}
    </AbsoluteFill>
  );
};
