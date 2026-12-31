import type { AnomalyDetectorName, ClassifierName, ClustererName, DriftDetectorName, GeneratorName, Params, Prequential, RegressorName, Stream, TransformName } from "./index.js";

export type StreamSpec =
    | { generator: GeneratorName; params?: Params }
    | { drift: { before: StreamSpec; after: StreamSpec; position: number; width?: number; seed?: number } }
    | { csv: string; target?: string; classification?: boolean; delimiter?: string }
    | { transform: { stream: StreamSpec; name: TransformName; params?: Params } }
    | { rare: { stream: StreamSpec; classIndex: number; keep: number; seed?: number } };

export interface EvaluationSpec {
    stream: StreamSpec;
    /** "supervised" (the default): a classifier or a regressor, by the stream. */
    task?: "supervised" | "anomaly" | "clustering";
    learner: { name: ClassifierName | RegressorName | AnomalyDetectorName | ClustererName; params?: Params };
    /** For `task: "anomaly"`: the index of the class that is the anomaly; the last one by default. */
    anomalyClass?: number;
    /** Instances in each window of `windows`; 1000 by default. */
    windowSize?: number;
    /** Classification only: fed with the errors of the learner. */
    detector?: { name: DriftDetectorName; params?: Params };
}

type Library = typeof import("./index.js");
export function buildStream(lib: Library, spec: StreamSpec): Stream;
export function buildEvaluation(lib: Library, spec: EvaluationSpec): Prequential;
