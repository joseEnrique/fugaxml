import type { ClassifierName, DriftDetectorName, GeneratorName, Params, Prequential, RegressorName, Stream } from "./index.js";

export type StreamSpec =
    | { generator: GeneratorName; params?: Params }
    | { drift: { before: StreamSpec; after: StreamSpec; position: number; width?: number; seed?: number } }
    | { csv: string; target?: string; classification?: boolean; delimiter?: string };

export interface EvaluationSpec {
    stream: StreamSpec;
    learner: { name: ClassifierName | RegressorName; params?: Params };
    /** Instances in each window of `windows`; 1000 by default. */
    windowSize?: number;
    /** Classification only: fed with the errors of the learner. */
    detector?: { name: DriftDetectorName; params?: Params };
}

type Library = typeof import("./index.js");
export function buildStream(lib: Library, spec: StreamSpec): Stream;
export function buildEvaluation(lib: Library, spec: EvaluationSpec): Prequential;
