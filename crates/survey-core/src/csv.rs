//! Zero-dependency RFC-4180 CSV parser for `survey-core` and `survey-cli`.

use crate::error::{Result, SurveyError};
use std::collections::BTreeMap;

/// Parsed tabular CSV dataset stored in columnar form.
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column headers in original order.
    pub headers: Vec<String>,
    /// Column values indexed by header name.
    pub columns: BTreeMap<String, Vec<String>>,
    /// Number of rows.
    pub n_rows: usize,
}

impl CsvTable {
    /// Parses a CSV document with a header row.
    pub fn parse(input: &str) -> Result<Self> {
        let rows = parse_csv_rows(input)?;
        if rows.is_empty() {
            return Err(SurveyError::EmptyData("CSV input is empty".to_string()));
        }
        let n_rows = rows.len() - 1;
        let mut rows = rows.into_iter();
        let headers = rows.next().unwrap_or_default();
        if headers.is_empty() {
            return Err(SurveyError::ParseError(
                "CSV header row is empty".to_string(),
            ));
        }
        let n_cols = headers.len();
        let mut cols: Vec<Vec<String>> = vec![Vec::with_capacity(n_rows); n_cols];
        for (r_idx, row) in rows.enumerate() {
            if row.len() != n_cols {
                return Err(SurveyError::ParseError(format!(
                    "CSV row {} has {} fields, expected {}",
                    r_idx + 2,
                    row.len(),
                    n_cols
                )));
            }
            for (c_idx, val) in row.into_iter().enumerate() {
                cols[c_idx].push(val);
            }
        }

        if n_rows == 0 {
            return Err(SurveyError::EmptyData(
                "CSV contains header only and zero data rows".to_string(),
            ));
        }
        let mut columns = BTreeMap::new();
        for (h, col) in headers.iter().zip(cols) {
            if columns.insert(h.clone(), col).is_some() {
                return Err(SurveyError::ParseError(format!(
                    "duplicate CSV header '{h}'"
                )));
            }
        }
        Ok(Self {
            headers,
            columns,
            n_rows,
        })
    }

    /// Extracts a numeric (`f64`) column by name.
    pub fn get_f64_col(&self, name: &str) -> Result<Vec<f64>> {
        let col = self
            .columns
            .get(name)
            .ok_or_else(|| SurveyError::ParseError(format!("missing CSV column '{name}'")))?;
        let mut out = Vec::with_capacity(col.len());
        for (i, s) in col.iter().enumerate() {
            let v: f64 = s.trim().parse().map_err(|_| {
                SurveyError::ParseError(format!(
                    "non-numeric value '{s}' in column '{name}' at row {}",
                    i + 1
                ))
            })?;
            if !v.is_finite() {
                return Err(SurveyError::ParseError(format!(
                    "non-finite value '{s}' in column '{name}' at row {}",
                    i + 1
                )));
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Extracts a string label column by name.
    pub fn get_str_col(&self, name: &str) -> Result<Vec<String>> {
        self.columns
            .get(name)
            .cloned()
            .ok_or_else(|| SurveyError::ParseError(format!("missing CSV column '{name}'")))
    }
}

fn parse_csv_rows(input: &str) -> Result<Vec<Vec<String>>> {
    let bytes = input.as_bytes();
    let mut rows = Vec::new();
    let mut cur_row = Vec::new();
    let mut cur_field = String::new();
    let mut in_quotes = false;
    let mut i = 0;

    // Strip optional UTF-8 BOM.
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        i = 3;
    }

    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    cur_field.push('"');
                    i += 2;
                } else {
                    in_quotes = false;
                    i += 1;
                }
            } else {
                let start = i;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += 1;
                }
                let s = std::str::from_utf8(&bytes[start..i])
                    .map_err(|_| SurveyError::ParseError("invalid UTF-8 in CSV".to_string()))?;
                cur_field.push_str(s);
            }
        } else if b == b'"' && cur_field.is_empty() {
            in_quotes = true;
            i += 1;
        } else if b == b',' {
            cur_row.push(std::mem::take(&mut cur_field));
            i += 1;
        } else if b == b'\r' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
            cur_row.push(std::mem::take(&mut cur_field));
            if !(cur_row.len() == 1 && cur_row[0].is_empty()) {
                rows.push(std::mem::take(&mut cur_row));
            } else {
                cur_row.clear();
            }
        } else if b == b'\n' {
            i += 1;
            cur_row.push(std::mem::take(&mut cur_field));
            if !(cur_row.len() == 1 && cur_row[0].is_empty()) {
                rows.push(std::mem::take(&mut cur_row));
            } else {
                cur_row.clear();
            }
        } else {
            let start = i;
            while i < bytes.len() && !matches!(bytes[i], b',' | b'\r' | b'\n') {
                i += 1;
            }
            let s = std::str::from_utf8(&bytes[start..i])
                .map_err(|_| SurveyError::ParseError("invalid UTF-8 in CSV".to_string()))?;
            cur_field.push_str(s);
        }
    }

    if in_quotes {
        return Err(SurveyError::ParseError(
            "unterminated quoted field in CSV".to_string(),
        ));
    }
    if !cur_field.is_empty() || !cur_row.is_empty() {
        cur_row.push(cur_field);
        if !(cur_row.len() == 1 && cur_row[0].is_empty()) {
            rows.push(cur_row);
        }
    }
    Ok(rows)
}
