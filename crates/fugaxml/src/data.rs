//! In-memory datasets, ARFF/CSV readers and writers, synthetic streams.
//!
//! ARFF is the interchange format for cross-library experiments because
//! MOA/CapyMOA read it natively: both libraries can then consume exactly the
//! same file in the same order.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::rng::Rng;
use crate::schema::{FeatureKind, Schema};

/// A dense, fully materialised stream: row-major features and labels.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    /// Kinds of the features and number of classes.
    pub schema: Schema,
    /// Row-major, `n_rows * n_features`. `NaN` = missing.
    pub x: Vec<f64>,
    /// Class index of each row.
    pub y: Vec<u32>,
    /// Name of each feature.
    pub feature_names: Vec<String>,
    /// Category names of each categorical feature (empty for numeric ones).
    pub categories: Vec<Vec<String>>,
    /// Name of each class, by class index.
    pub class_names: Vec<String>,
}

impl Dataset {
    /// Number of rows (instances).
    pub fn n_rows(&self) -> usize {
        self.y.len()
    }

    /// Feature values of row `i`.
    pub fn row(&self, i: usize) -> &[f64] {
        let nf = self.schema.n_features();
        &self.x[i * nf..(i + 1) * nf]
    }

    fn from_parts(kinds: Vec<FeatureKind>, n_classes: usize, x: Vec<f64>, y: Vec<u32>) -> Self {
        let schema = Schema::new(kinds, n_classes).expect("generator schema is valid");
        let feature_names = (0..schema.n_features()).map(|i| format!("x{i}")).collect();
        let categories = schema
            .kinds()
            .iter()
            .map(|k| match k {
                FeatureKind::Numeric => Vec::new(),
                FeatureKind::Categorical(c) => (0..*c).map(|v| format!("v{v}")).collect(),
            })
            .collect();
        let class_names = (0..n_classes).map(|c| format!("c{c}")).collect();
        Self { schema, x, y, feature_names, categories, class_names }
    }

    /// Writes the dataset as ARFF (class is the last attribute, `?` = missing).
    /// Numbers use Rust's shortest round-trip formatting, so reading the file
    /// back yields bit-identical `f64` values.
    pub fn write_arff(&self, path: impl AsRef<Path>, relation: &str) -> Result<()> {
        let mut s = String::with_capacity(self.x.len() * 12);
        writeln!(s, "@relation {relation}\n").unwrap();
        for (i, name) in self.feature_names.iter().enumerate() {
            match self.schema.kind(i) {
                FeatureKind::Numeric => writeln!(s, "@attribute {name} numeric").unwrap(),
                FeatureKind::Categorical(_) => {
                    writeln!(s, "@attribute {name} {{{}}}", self.categories[i].join(",")).unwrap()
                }
            }
        }
        writeln!(s, "@attribute class {{{}}}\n\n@data", self.class_names.join(",")).unwrap();
        let nf = self.schema.n_features();
        for (row, &y) in self.x.chunks_exact(nf).zip(&self.y) {
            for (f, &v) in row.iter().enumerate() {
                if v.is_nan() {
                    s.push('?');
                } else {
                    match self.schema.kind(f) {
                        FeatureKind::Numeric => write!(s, "{v}").unwrap(),
                        FeatureKind::Categorical(_) => s.push_str(&self.categories[f][v as usize]),
                    }
                }
                s.push(',');
            }
            s.push_str(&self.class_names[y as usize]);
            s.push('\n');
        }
        fs::write(path, s)?;
        Ok(())
    }
}

/// Splits a line on commas that are outside single/double quotes, trimming
/// blanks and removing the quotes.
fn split_csv(line: &str, out: &mut Vec<String>) {
    split_delimited(line, ',', out)
}

fn split_delimited(line: &str, delimiter: char, out: &mut Vec<String>) {
    out.clear();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in line.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch == delimiter => {
                out.push(cur.trim().to_string());
                cur.clear();
            }
            None => cur.push(ch),
        }
    }
    out.push(cur.trim().to_string());
}

fn parse_err(line: usize, message: impl Into<String>) -> Error {
    Error::Parse { line, message: message.into() }
}

/// Reads a dense ARFF file whose **last attribute is the nominal class**.
///
/// Supported: `numeric`/`real`/`integer` and nominal `{a,b,...}` attributes,
/// `%` comments, quoted names/values, `?` for missing feature values.
/// Not supported: sparse rows, string/date attributes, instance weights,
/// missing class values.
pub fn read_arff(path: impl AsRef<Path>) -> Result<Dataset> {
    let text = fs::read_to_string(path)?;
    let mut names: Vec<String> = Vec::new();
    let mut cats: Vec<Vec<String>> = Vec::new();
    let mut numeric: Vec<bool> = Vec::new();
    let mut in_data = false;
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut toks = Vec::new();
    let mut n_attrs = 0usize;
    for (ln, raw) in text.lines().enumerate() {
        let ln = ln + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('%') {
            continue;
        }
        if !in_data {
            let lower = line.to_ascii_lowercase();
            if lower.starts_with("@relation") {
                continue;
            } else if lower.starts_with("@attribute") {
                let rest = line["@attribute".len()..].trim_start();
                let (name, ty) = if let Some(q) = rest.chars().next().filter(|c| *c == '\'' || *c == '"') {
                    let end = rest[1..].find(q).ok_or_else(|| parse_err(ln, "unterminated attribute name"))?;
                    (&rest[1..1 + end], rest[end + 2..].trim())
                } else {
                    let end = rest.find(char::is_whitespace).ok_or_else(|| parse_err(ln, "attribute without type"))?;
                    (&rest[..end], rest[end..].trim())
                };
                names.push(name.to_string());
                if ty.starts_with('{') {
                    let inner = ty.trim_start_matches('{').trim_end_matches('}');
                    split_csv(inner, &mut toks);
                    if toks.iter().any(|t| t.is_empty()) {
                        return Err(parse_err(ln, "empty nominal value"));
                    }
                    cats.push(toks.clone());
                    numeric.push(false);
                } else {
                    let t = ty.to_ascii_lowercase();
                    if !(t.starts_with("numeric") || t.starts_with("real") || t.starts_with("integer")) {
                        return Err(parse_err(ln, format!("unsupported attribute type `{ty}`")));
                    }
                    cats.push(Vec::new());
                    numeric.push(true);
                }
            } else if lower.starts_with("@data") {
                n_attrs = names.len();
                if n_attrs < 2 {
                    return Err(parse_err(ln, "need at least one feature and the class attribute"));
                }
                if numeric[n_attrs - 1] {
                    return Err(parse_err(ln, "the last attribute (class) must be nominal"));
                }
                in_data = true;
            } else {
                return Err(parse_err(ln, format!("unexpected header line `{line}`")));
            }
            continue;
        }
        if line.starts_with('{') {
            return Err(parse_err(ln, "sparse ARFF rows are not supported"));
        }
        split_csv(line, &mut toks);
        if toks.len() != n_attrs {
            return Err(parse_err(ln, format!("expected {n_attrs} values, found {}", toks.len())));
        }
        for (f, tok) in toks.iter().enumerate() {
            let last = f == n_attrs - 1;
            let v = if tok == "?" {
                if last {
                    return Err(parse_err(ln, "missing class value"));
                }
                f64::NAN
            } else if numeric[f] {
                tok.parse::<f64>().map_err(|_| parse_err(ln, format!("bad number `{tok}`")))?
            } else {
                cats[f]
                    .iter()
                    .position(|c| c == tok)
                    .ok_or_else(|| parse_err(ln, format!("value `{tok}` not declared for attribute `{}`", names[f])))?
                    as f64
            };
            if last {
                y.push(v as u32);
            } else {
                x.push(v);
            }
        }
    }
    if !in_data {
        return Err(parse_err(0, "no @data section"));
    }
    let class_names = cats.pop().expect("class attribute exists");
    names.pop();
    let kinds = cats
        .iter()
        .map(|c| if c.is_empty() { FeatureKind::Numeric } else { FeatureKind::Categorical(c.len() as u32) })
        .collect();
    let schema = Schema::new(kinds, class_names.len().max(2))?;
    Ok(Dataset { schema, x, y, feature_names: names, categories: cats, class_names })
}

/// Reads a CSV file of numbers with a header row: the names and the values by
/// rows. Blank lines and lines that start with `#` are skipped.
pub fn read_csv_table(path: impl AsRef<Path>) -> Result<(Vec<String>, Vec<f64>)> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines().enumerate();
    let header = lines.next().map_or("", |(_, l)| l);
    let names: Vec<String> = header.trim_end_matches(['\r', '\n']).split(',').map(|h| h.trim().trim_matches(|c| c == '\'' || c == '"').to_string()).collect();
    let mut values = Vec::new();
    for (ln, raw) in lines {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let before = values.len();
        for tok in line.split(',') {
            values.push(tok.trim().parse::<f64>().map_err(|_| parse_err(ln + 1, format!("bad number `{}`", tok.trim())))?);
        }
        if values.len() - before != names.len() {
            return Err(parse_err(ln + 1, format!("a row has {} values for {} columns", values.len() - before, names.len())));
        }
    }
    Ok((names, values))
}

/// The columns of an ARFF file as numbers, with no column taken as a class
/// (multi-label files): names, the values of each nominal column (empty for
/// a numeric one) and the values by rows.
pub struct ArffTable {
    /// Name of each column.
    pub names: Vec<String>,
    /// Values of each nominal column, in the order the file declares them (empty for a
    /// numeric column).
    pub nominal: Vec<Vec<String>>,
    /// Row-major values, one per column: a nominal value is its position in `nominal`,
    /// a missing one is NaN.
    pub values: Vec<f64>,
}

/// Reads every column of a dense or sparse ARFF file (as MULAN and MEKA
/// distribute multi-label data). A nominal value is its position among the
/// values of its column, `?` is NaN, and what a sparse row does not list is 0.
pub fn read_arff_table(path: impl AsRef<Path>) -> Result<ArffTable> {
    let text = String::from_utf8_lossy(&fs::read(path)?).into_owned();
    let mut table = ArffTable { names: Vec::new(), nominal: Vec::new(), values: Vec::new() };
    let (mut in_data, mut toks) = (false, Vec::new());
    for (ln, raw) in text.lines().enumerate() {
        let ln = ln + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('%') {
            continue;
        }
        if !in_data {
            let lower = line.to_ascii_lowercase();
            if lower.starts_with("@attribute") {
                let rest = line["@attribute".len()..].trim_start();
                let (name, ty) = if let Some(q) = rest.chars().next().filter(|c| *c == '\'' || *c == '"') {
                    let end = rest[1..].find(q).ok_or_else(|| parse_err(ln, "unterminated attribute name"))?;
                    (&rest[1..1 + end], rest[end + 2..].trim())
                } else {
                    let end = rest.find(char::is_whitespace).ok_or_else(|| parse_err(ln, "attribute without type"))?;
                    (&rest[..end], rest[end..].trim())
                };
                table.names.push(name.trim().to_string());
                if ty.starts_with('{') {
                    let end = ty.rfind('}').ok_or_else(|| parse_err(ln, "nominal values without a closing brace"))?;
                    split_csv(&ty[1..end], &mut toks);
                    table.nominal.push(toks.clone());
                } else {
                    let t = ty.to_ascii_lowercase();
                    if !matches!(t.split_whitespace().next(), Some("numeric" | "real" | "integer")) {
                        return Err(parse_err(ln, format!("attribute '{name}' has type '{ty}'; only numeric and nominal attributes are read")));
                    }
                    table.nominal.push(Vec::new());
                }
            } else if lower.starts_with("@data") {
                in_data = true;
            }
            continue;
        }
        let n = table.names.len();
        let start = table.values.len();
        table.values.resize(start + n, 0.0);
        let set = |index: usize, tok: &str, values: &mut [f64]| -> Result<()> {
            let tok = tok.trim().trim_matches(|c| c == '\'' || c == '"');
            let cats = table.nominal.get(index).ok_or_else(|| parse_err(ln, format!("column {index} of {n}")))?;
            values[start + index] = if tok == "?" {
                f64::NAN
            } else if cats.is_empty() {
                tok.parse().map_err(|_| parse_err(ln, format!("bad number `{tok}`")))?
            } else {
                cats.iter().position(|c| c == tok).ok_or_else(|| parse_err(ln, format!("`{tok}` is not a value of column {index}")))? as f64
            };
            Ok(())
        };
        if line.starts_with('{') {
            split_csv(line.trim_matches(|c| c == '{' || c == '}'), &mut toks);
            for pair in toks.iter().filter(|p| !p.is_empty()) {
                let (index, value) = pair.split_once(char::is_whitespace).ok_or_else(|| parse_err(ln, format!("`{pair}` is not an index and a value")))?;
                let index = index.parse().map_err(|_| parse_err(ln, format!("bad column index `{index}`")))?;
                set(index, value, &mut table.values)?;
            }
        } else {
            split_csv(line, &mut toks);
            if toks.len() != n {
                return Err(parse_err(ln, format!("a row has {} values for {n} attributes", toks.len())));
            }
            for (index, tok) in toks.iter().enumerate() {
                set(index, tok, &mut table.values)?;
            }
        }
    }
    Ok(table)
}

/// Options for [`read_csv_with`].
#[derive(Debug, Clone, PartialEq)]
pub struct CsvOptions {
    /// Column holding the class; negative values count from the end
    /// (`-1` = last column, the default).
    pub class_index: i64,
    /// Columns (by position in the file) to treat as nominal even if every
    /// value parses as a number.
    pub nominal: Vec<usize>,
    /// Character that separates the fields (default `,`).
    pub delimiter: char,
}

impl Default for CsvOptions {
    fn default() -> Self {
        Self { class_index: -1, nominal: Vec::new(), delimiter: ',' }
    }
}

fn is_missing(tok: &str) -> bool {
    tok.is_empty() || tok == "?" || tok.eq_ignore_ascii_case("nan") || tok.eq_ignore_ascii_case("na")
}

/// Reads a CSV with a header row and the class in the last column.
/// See [`read_csv_with`].
pub fn read_csv(path: impl AsRef<Path>) -> Result<Dataset> {
    read_csv_with(path, &CsvOptions::default())
}

/// Reads a CSV with a header row.
///
/// * A feature column is **numeric** when every non-missing value parses as
///   a number (and it is not listed in `options.nominal`); otherwise it is
///   **nominal** and its distinct values become categories.
/// * The class column is always nominal: labels are arbitrary strings.
/// * Categories and class labels are indexed in **sorted order**, so the
///   mapping does not depend on row order.
/// * Empty cells, `?`, `NA` and `NaN` are missing values (not allowed in the
///   class column).
pub fn read_csv_with(path: impl AsRef<Path>, options: &CsvOptions) -> Result<Dataset> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty());
    let (_, header) = lines.next().ok_or_else(|| parse_err(0, "empty file"))?;
    let mut toks = Vec::new();
    split_delimited(header, options.delimiter, &mut toks);
    let n_cols = toks.len();
    if n_cols < 2 {
        return Err(parse_err(1, "need at least one feature column and the class column"));
    }
    let resolved = if options.class_index < 0 { n_cols as i64 + options.class_index } else { options.class_index };
    if resolved < 0 || resolved >= n_cols as i64 {
        return Err(Error::InvalidConfig(format!(
            "class_index {} out of range for {n_cols} columns",
            options.class_index
        )));
    }
    let class_col = resolved as usize;
    if let Some(bad) = options.nominal.iter().find(|c| **c >= n_cols) {
        return Err(Error::InvalidConfig(format!("nominal column {bad} out of range for {n_cols} columns")));
    }
    let names = toks.clone();
    // Keep the raw cells column-wise until the column types are known.
    let mut cells: Vec<Vec<String>> = vec![Vec::new(); n_cols];
    for (ln, line) in lines {
        split_delimited(line, options.delimiter, &mut toks);
        if toks.len() != n_cols {
            return Err(parse_err(ln + 1, format!("expected {n_cols} values, found {}", toks.len())));
        }
        if is_missing(&toks[class_col]) {
            return Err(parse_err(ln + 1, "missing class value"));
        }
        for (col, tok) in toks.iter_mut().enumerate() {
            cells[col].push(std::mem::take(tok));
        }
    }
    let n_rows = cells[0].len();
    let sorted_distinct = |col: &[String]| {
        let mut v: Vec<String> = col.iter().filter(|t| !is_missing(t)).cloned().collect();
        v.sort();
        v.dedup();
        v
    };
    let class_names = sorted_distinct(&cells[class_col]);
    let y = cells[class_col].iter().map(|l| class_names.binary_search(l).expect("label present") as u32).collect();

    let feature_cols: Vec<usize> = (0..n_cols).filter(|c| *c != class_col).collect();
    let nf = feature_cols.len();
    let mut kinds = Vec::with_capacity(nf);
    let mut categories = Vec::with_capacity(nf);
    let mut x = vec![0.0f64; n_rows * nf];
    for (f, &col) in feature_cols.iter().enumerate() {
        let column = &cells[col];
        let numeric = !options.nominal.contains(&col)
            && column.iter().all(|t| is_missing(t) || t.parse::<f64>().is_ok());
        if numeric {
            for (row, tok) in column.iter().enumerate() {
                x[row * nf + f] = if is_missing(tok) { f64::NAN } else { tok.parse::<f64>().expect("checked above") };
            }
            kinds.push(FeatureKind::Numeric);
            categories.push(Vec::new());
        } else {
            let cats = sorted_distinct(column);
            if cats.is_empty() {
                return Err(parse_err(1, format!("column `{}` has no values", names[col])));
            }
            for (row, tok) in column.iter().enumerate() {
                x[row * nf + f] =
                    if is_missing(tok) { f64::NAN } else { cats.binary_search(tok).expect("category present") as f64 };
            }
            kinds.push(FeatureKind::Categorical(cats.len() as u32));
            categories.push(cats);
        }
    }
    let schema = Schema::new(kinds, class_names.len().max(2))?;
    let feature_names = feature_cols.iter().map(|c| names[*c].clone()).collect();
    Ok(Dataset { schema, x, y, feature_names, categories, class_names })
}

// ---------------------------------------------------------------------------
// Synthetic streams (deterministic for a given seed)
// ---------------------------------------------------------------------------

/// SEA concepts (Street & Kim): three uniform features in `[0, 10]`, class 1
/// iff `x0 + x1 <= theta`. `theta` cycles through `[8, 9, 7, 9.5]`, switching
/// abruptly every `concept_len` instances; labels are flipped with
/// probability `noise`.
pub fn sea(n: usize, concept_len: usize, noise: f64, seed: u64) -> Dataset {
    const THETAS: [f64; 4] = [8.0, 9.0, 7.0, 9.5];
    let mut r = Rng::new(seed);
    let mut x = Vec::with_capacity(n * 3);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let theta = THETAS[(i / concept_len.max(1)) % THETAS.len()];
        let v = [r.next_f64() * 10.0, r.next_f64() * 10.0, r.next_f64() * 10.0];
        let mut c = (v[0] + v[1] <= theta) as u32;
        if r.next_f64() < noise {
            c ^= 1;
        }
        x.extend_from_slice(&v);
        y.push(c);
    }
    Dataset::from_parts(vec![FeatureKind::Numeric; 3], 2, x, y)
}

/// Random RBF: `n_centroids` Gaussian blobs in `[0, 1]^d`, each with a class
/// and a spread. Every `concept_len` instances (0 = never) all centroids are
/// redrawn, which is an abrupt change of the whole concept.
pub fn rbf(n: usize, n_features: usize, n_classes: usize, n_centroids: usize, concept_len: usize, seed: u64) -> Dataset {
    let mut r = Rng::new(seed);
    let mut centers = vec![0.0; n_centroids * n_features];
    let mut classes = vec![0u32; n_centroids];
    let mut spread = vec![0.0; n_centroids];
    let redraw = |r: &mut Rng, centers: &mut [f64], classes: &mut [u32], spread: &mut [f64]| {
        centers.iter_mut().for_each(|c| *c = r.next_f64());
        for (i, c) in classes.iter_mut().enumerate() {
            // Guarantee every class owns at least one centroid when possible.
            *c = if i < n_classes { i as u32 } else { r.below(n_classes as u32) };
        }
        spread.iter_mut().for_each(|s| *s = 0.05 + 0.1 * r.next_f64());
    };
    redraw(&mut r, &mut centers, &mut classes, &mut spread);
    let mut x = Vec::with_capacity(n * n_features);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        if concept_len > 0 && i > 0 && i % concept_len == 0 {
            redraw(&mut r, &mut centers, &mut classes, &mut spread);
        }
        let c = r.below(n_centroids as u32) as usize;
        for f in 0..n_features {
            x.push(centers[c * n_features + f] + r.gaussian() * spread[c]);
        }
        y.push(classes[c]);
    }
    Dataset::from_parts(vec![FeatureKind::Numeric; n_features], n_classes, x, y)
}

/// Mixed numeric/categorical stream with missing values: 3 numeric features,
/// 3 categorical (cardinalities 4, 3, 5), 3 classes. The class depends on
/// `cat0` and on thresholds over `x0`/`x1`; `missing` is the per-cell
/// probability of a missing value; 5% label noise.
pub fn mixed(n: usize, missing: f64, seed: u64) -> Dataset {
    let mut r = Rng::new(seed);
    let kinds = vec![
        FeatureKind::Numeric,
        FeatureKind::Categorical(4),
        FeatureKind::Numeric,
        FeatureKind::Categorical(3),
        FeatureKind::Numeric,
        FeatureKind::Categorical(5),
    ];
    let mut x = Vec::with_capacity(n * 6);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let x0 = r.gaussian();
        let c0 = r.below(4) as f64;
        let x1 = r.next_f64() * 4.0;
        let c1 = r.below(3) as f64;
        let x2 = r.gaussian() * 2.0;
        let c2 = r.below(5) as f64;
        let mut class = if c0 < 2.0 {
            (x0 > 0.3) as u32
        } else if x1 > 2.0 {
            2
        } else {
            (c1 == 1.0) as u32
        };
        if r.next_f64() < 0.05 {
            class = r.below(3);
        }
        for v in [x0, c0, x1, c1, x2, c2] {
            x.push(if r.next_f64() < missing { f64::NAN } else { v });
        }
        y.push(class);
    }
    Dataset::from_parts(kinds, 3, x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fugaxml-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn arff_round_trip_is_bit_exact() {
        let d = mixed(500, 0.1, 3);
        let p = tmp("mixed.arff");
        d.write_arff(&p, "mixed").unwrap();
        let back = read_arff(&p).unwrap();
        assert_eq!(back.schema, d.schema);
        assert_eq!(back.y, d.y);
        assert_eq!(back.x.len(), d.x.len());
        for (a, b) in back.x.iter().zip(&d.x) {
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
        }
        assert!(d.x.iter().any(|v| v.is_nan()));
    }

    #[test]
    fn arff_parses_quotes_comments_and_reports_errors() {
        let p = tmp("q.arff");
        fs::write(
            &p,
            "% comment\n@RELATION 'my rel'\n@ATTRIBUTE 'a b' REAL\n@attribute col {'x,1', y}\n@attribute class {no,yes}\n@DATA\n1.5,'x,1',yes\n?,y,no\n",
        )
        .unwrap();
        let d = read_arff(&p).unwrap();
        assert_eq!(d.feature_names, vec!["a b", "col"]);
        assert_eq!(d.schema.kinds(), &[FeatureKind::Numeric, FeatureKind::Categorical(2)]);
        assert_eq!(d.y, vec![1, 0]);
        assert_eq!(d.x[1], 0.0);
        assert!(d.x[2].is_nan());

        fs::write(&p, "@relation r\n@attribute a numeric\n@attribute class {a,b}\n@data\n1,c\n").unwrap();
        assert!(matches!(read_arff(&p), Err(Error::Parse { line: 5, .. })));
        fs::write(&p, "@relation r\n@attribute a numeric\n@attribute class {a,b}\n@data\n1,2,a\n").unwrap();
        assert!(matches!(read_arff(&p), Err(Error::Parse { line: 5, .. })));
        assert!(matches!(read_arff(tmp("does-not-exist.arff")), Err(Error::Io(_))));
    }

    #[test]
    fn csv_reader_maps_labels_in_sorted_order() {
        let p = tmp("d.csv");
        fs::write(&p, "a,b,label\n1,2,dog\n3,,cat\n5,6,dog\n").unwrap();
        let d = read_csv(&p).unwrap();
        assert_eq!(d.class_names, vec!["cat", "dog"]);
        assert_eq!(d.y, vec![1, 0, 1]);
        assert!(d.x[3].is_nan());
        assert_eq!(d.schema.n_features(), 2);
    }

    #[test]
    fn csv_reader_infers_nominal_columns_and_honours_options() {
        let p = tmp("n.csv");
        fs::write(&p, "id;colour;size;label;code\n1;red;1.5;yes;7\n2;blue;?;no;8\n3;;2.5;yes;7\n4;red;NaN;no;9\n").unwrap();
        let opts = CsvOptions { class_index: 3, nominal: vec![4], delimiter: ';' };
        let d = read_csv_with(&p, &opts).unwrap();
        assert_eq!(d.feature_names, vec!["id", "colour", "size", "code"]);
        assert_eq!(
            d.schema.kinds(),
            &[FeatureKind::Numeric, FeatureKind::Categorical(2), FeatureKind::Numeric, FeatureKind::Categorical(3)]
        );
        assert_eq!(d.categories[1], vec!["blue", "red"]);
        assert_eq!(d.categories[3], vec!["7", "8", "9"]);
        assert_eq!(d.class_names, vec!["no", "yes"]);
        assert_eq!(d.y, vec![1, 0, 1, 0]);
        assert_eq!(d.row(0), &[1.0, 1.0, 1.5, 0.0]);
        assert!(d.row(1)[2].is_nan() && d.row(2)[1].is_nan() && d.row(3)[2].is_nan());
        assert_eq!(d.row(3)[3], 2.0);
        d.schema.validate_block(&d.x, &d.y, None).unwrap();
        // The same file with the default comma delimiter is a single column.
        assert!(read_csv(&p).is_err());
        assert!(read_csv_with(&p, &CsvOptions { class_index: 9, ..opts.clone() }).is_err());
        assert_eq!(read_csv_with(&p, &CsvOptions { class_index: -2, ..opts.clone() }).unwrap().y, d.y);
        fs::write(&p, "a,label\n1,x\n2,\n").unwrap();
        assert!(matches!(read_csv(&p), Err(Error::Parse { line: 3, .. })));
    }

    #[test]
    fn generators_are_deterministic_and_valid() {
        assert_eq!(sea(1000, 250, 0.1, 5), sea(1000, 250, 0.1, 5));
        assert_ne!(sea(1000, 250, 0.1, 5).x, sea(1000, 250, 0.1, 6).x);
        for d in [sea(2000, 500, 0.1, 1), rbf(2000, 10, 4, 20, 700, 2), mixed(2000, 0.05, 3)] {
            let w = vec![1.0; d.n_rows()];
            d.schema.validate_block(&d.x, &d.y, Some(&w)).unwrap();
            let mut seen = vec![false; d.schema.n_classes()];
            d.y.iter().for_each(|c| seen[*c as usize] = true);
            assert!(seen.iter().all(|s| *s));
        }
    }
}

/// A CSV file read a few rows at a time, with the columns and their values
/// declared beforehand, so that memory stays at one chunk and the encoding
/// of categories and classes cannot change from one chunk to the next.
pub struct CsvChunks {
    reader: std::io::BufReader<fs::File>,
    delimiter: char,
    n_cols: usize,
    features: Vec<(usize, Option<std::collections::HashMap<String, f64>>, String)>,
    target: (usize, Option<std::collections::HashMap<String, f64>>),
    unknown_is_missing: bool,
    line: usize,
}

impl CsvChunks {
    /// `features`: name and, for a nominal column, its values in order.
    /// `target`: name of the column and the class labels in order, or `None`
    /// for a numeric target. Columns of the file that are not named are
    /// skipped. With `unknown_is_missing` a nominal value that was not
    /// declared is read as missing (NaN) instead of being an error.
    pub fn open(
        path: impl AsRef<Path>,
        delimiter: char,
        features: &[(String, Option<Vec<String>>)],
        target: (&str, Option<Vec<String>>),
        unknown_is_missing: bool,
    ) -> Result<Self> {
        use std::io::BufRead as _;
        let mut reader = std::io::BufReader::new(fs::File::open(path)?);
        let mut header = String::new();
        reader.read_line(&mut header)?;
        let mut names = Vec::new();
        split_delimited(header.trim_end_matches(['\r', '\n']), delimiter, &mut names);
        let find = |name: &str| {
            names.iter().position(|n| n == name).ok_or_else(|| parse_err(1, format!("the file has no column `{name}`")))
        };
        let index = |values: Vec<String>| values.into_iter().enumerate().map(|(i, v)| (v, i as f64)).collect();
        let features = features
            .iter()
            .map(|(name, values)| Ok((find(name)?, values.clone().map(index), name.clone())))
            .collect::<Result<Vec<_>>>()?;
        let target = (find(target.0)?, target.1.map(index));
        Ok(Self { reader, delimiter, n_cols: names.len(), features, target, unknown_is_missing, line: 1 })
    }

    /// The next rows, at most `rows`: the feature values by rows and the
    /// targets (class indices or numbers). Both are empty at the end of the file.
    pub fn next_chunk(&mut self, rows: usize) -> Result<(Vec<f64>, Vec<f64>)> {
        use std::io::BufRead as _;
        let (mut x, mut y) = (Vec::with_capacity(rows * self.features.len()), Vec::with_capacity(rows));
        let (mut raw, mut toks) = (String::new(), Vec::new());
        while y.len() < rows {
            raw.clear();
            if self.reader.read_line(&mut raw)? == 0 {
                break;
            }
            self.line += 1;
            let line = raw.trim_end_matches(['\r', '\n']);
            if line.trim().is_empty() {
                continue;
            }
            split_delimited(line, self.delimiter, &mut toks);
            if toks.len() != self.n_cols {
                return Err(parse_err(self.line, format!("expected {} values, found {}", self.n_cols, toks.len())));
            }
            for (col, values, name) in &self.features {
                let tok = toks[*col].as_str();
                x.push(match values {
                    _ if is_missing(tok) => f64::NAN,
                    None => tok.parse::<f64>().map_err(|_| parse_err(self.line, format!("bad number `{tok}` in column `{name}`")))?,
                    Some(values) => match values.get(tok) {
                        Some(&v) => v,
                        None if self.unknown_is_missing => f64::NAN,
                        None => return Err(parse_err(self.line, format!("value `{tok}` not declared for column `{name}`"))),
                    },
                });
            }
            let tok = toks[self.target.0].as_str();
            y.push(match &self.target.1 {
                _ if is_missing(tok) => return Err(parse_err(self.line, "missing target value")),
                None => match tok.parse::<f64>() {
                    Ok(v) if v.is_finite() => v,
                    _ => return Err(parse_err(self.line, format!("bad target `{tok}`"))),
                },
                Some(labels) => *labels.get(tok).ok_or_else(|| parse_err(self.line, format!("class `{tok}` is not in the schema")))?,
            });
        }
        Ok((x, y))
    }
}
