import "./index.css";
import { Composition } from "remotion";
import { ExplainerVideo, TOTAL_DURATION } from "./ExplainerVideo";
import { MechViz, MECH_DURATION } from "./MechViz";

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="MechViz"
        component={MechViz}
        durationInFrames={MECH_DURATION}
        fps={30}
        width={1920}
        height={1080}
      />
      <Composition
        id="ExecutionState"
        component={ExplainerVideo}
        durationInFrames={TOTAL_DURATION}
        fps={30}
        width={1920}
        height={1080}
      />
    </>
  );
};
