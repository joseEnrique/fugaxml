import type { AnomalyMetrics, ClassificationMetrics, ClusteringMetrics, RegressionMetrics } from "./index.js";
import type { EvaluationSpec } from "./spec.js";

export interface Report {
    type: "progress" | "done";
    /** Instances processed so far. */
    instances: number;
    metrics: ClassificationMetrics | RegressionMetrics | AnomalyMetrics | ClusteringMetrics;
    /** The windows completed since the last report; null where the measure is not defined. */
    windows: (number | null)[];
    /** The drifts signalled since the last report (instances counted from 1). */
    drifts: number[];
    modelBytes: number;
    /** Since the evaluation started. */
    seconds: number;
}

export class EvaluationWorker {
    constructor(worker?: unknown);
    run(spec: EvaluationSpec, options?: { limit?: number; chunk?: number; onProgress?: (report: Report) => void }): Promise<Report>;
    stop(): void;
    terminate(): Promise<unknown>;
}
