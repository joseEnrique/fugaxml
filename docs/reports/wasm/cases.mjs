// The cases of bench.mjs and bench.py: learner, generator, parameters (by the names of the Rust core).
export const INSTANCES = 200_000;
export const CASES = [
    ["NaiveBayes", "SEA", {}], ["NaiveBayes", "Agrawal", {}],
    ["HoeffdingTree", "SEA", {}], ["HoeffdingTree", "Agrawal", {}],
    ["HoeffdingAdaptiveTree", "SEA", {}], ["HoeffdingAdaptiveTree", "Agrawal", {}],
    ["SGDClassifier", "SEA", {}], ["KNN", "SEA", {}],
    ["AdaptiveRandomForestClassifier", "SEA", { n_trees: 10 }], ["AdaptiveRandomForestClassifier", "Agrawal", { n_trees: 10 }],
];
