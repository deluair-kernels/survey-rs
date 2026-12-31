//! Zero-dependency pure `std` JSON parser and formatter for `survey-core` and `survey-cli`.

use crate::error::{Result, SurveyError};
use std::collections::BTreeMap;

/// Minimal JSON value tree.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number (`f64`).
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object preserving deterministic key order.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON document from a UTF-8 string.
    pub fn parse(input: &str) -> Result<Self> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(SurveyError::ParseError(format!(
                "trailing characters at byte {}",
                p.pos
            )));
        }
        Ok(val)
    }

    /// Returns object map reference if `self` is `Object`.
    pub fn as_object(&self) -> Result<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(m) => Ok(m),
            _ => Err(SurveyError::ParseError("expected JSON object".to_string())),
        }
    }

    /// Returns array slice if `self` is `Array`.
    pub fn as_array(&self) -> Result<&[JsonValue]> {
        match self {
            Self::Array(a) => Ok(a),
            _ => Err(SurveyError::ParseError("expected JSON array".to_string())),
        }
    }

    /// Returns string slice if `self` is `String`.
    pub fn as_str(&self) -> Result<&str> {
        match self {
            Self::String(s) => Ok(s.as_str()),
            _ => Err(SurveyError::ParseError("expected JSON string".to_string())),
        }
    }

    /// Returns `f64` if `self` is `Number`.
    pub fn as_f64(&self) -> Result<f64> {
        match self {
            Self::Number(x) => Ok(*x),
            _ => Err(SurveyError::ParseError("expected JSON number".to_string())),
        }
    }

    /// Returns `bool` if `self` is `Bool`.
    pub fn as_bool(&self) -> Result<bool> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err(SurveyError::ParseError("expected JSON boolean".to_string())),
        }
    }

    /// Converts scalar values (`String`, `Number`, `Bool`) to a string label.
    pub fn as_label(&self) -> Result<String> {
        match self {
            Self::String(s) => Ok(s.clone()),
            Self::Number(x) => {
                if !x.is_finite() {
                    return Err(SurveyError::ParseError(
                        "non-finite number cannot be a label".to_string(),
                    ));
                }
                if (x - x.round()).abs() < 1e-12 && x.abs() < 1e15 {
                    Ok(format!("{}", x.round() as i64))
                } else {
                    Ok(format!("{x}"))
                }
            }
            Self::Bool(b) => Ok(b.to_string()),
            _ => Err(SurveyError::ParseError(
                "expected scalar value for label".to_string(),
            )),
        }
    }

    /// Formats `self` as compact JSON string.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out, None, 0);
        out
    }

    /// Formats `self` as pretty-printed JSON string.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out, Some(2), 0);
        out
    }

    fn write_to(&self, out: &mut String, indent: Option<usize>, depth: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Number(x) => {
                if x.is_finite() {
                    if *x == 0.0 {
                        out.push('0');
                    } else {
                        out.push_str(&format!("{x}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_escaped_str(out, s),
            Self::Array(arr) => {
                if arr.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, v) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(sp) = indent {
                        out.push('\n');
                        for _ in 0..((depth + 1) * sp) {
                            out.push(' ');
                        }
                    }
                    v.write_to(out, indent, depth + 1);
                }
                if let Some(sp) = indent {
                    out.push('\n');
                    for _ in 0..(depth * sp) {
                        out.push(' ');
                    }
                }
                out.push(']');
            }
            Self::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(sp) = indent {
                        out.push('\n');
                        for _ in 0..((depth + 1) * sp) {
                            out.push(' ');
                        }
                    }
                    write_escaped_str(out, k);
                    out.push(':');
                    if indent.is_some() {
                        out.push(' ');
                    }
                    v.write_to(out, indent, depth + 1);
                }
                if let Some(sp) = indent {
                    out.push('\n');
                    for _ in 0..(depth * sp) {
                        out.push(' ');
                    }
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, b: u8) -> Result<()> {
        if self.peek() == Some(b) {
            self.pos += 1;
            Ok(())
        } else {
            Err(SurveyError::ParseError(format!(
                "expected '{}' at byte {}",
                b as char, self.pos
            )))
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(SurveyError::ParseError(format!(
                "unexpected byte '{}' at pos {}",
                b as char, self.pos
            ))),
            None => Err(SurveyError::ParseError(
                "unexpected end of JSON input".to_string(),
            )),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(SurveyError::ParseError(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        self.expect_byte(b'"')?;
        let mut s = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(s);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(SurveyError::ParseError("unterminated escape".to_string()));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'b' => s.push('\x08'),
                    b'f' => s.push('\x0c'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err(SurveyError::ParseError(
                                "incomplete unicode escape".to_string(),
                            ));
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|_| SurveyError::ParseError("invalid utf8".to_string()))?;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| {
                            SurveyError::ParseError("invalid hex escape".to_string())
                        })?;
                        self.pos += 4;
                        let ch = char::from_u32(code).ok_or_else(|| {
                            SurveyError::ParseError("invalid unicode scalar".to_string())
                        })?;
                        s.push(ch);
                    }
                    _ => {
                        return Err(SurveyError::ParseError(format!(
                            "unknown escape '\\{}'",
                            esc as char
                        )))
                    }
                }
            } else if b < 0x80 {
                s.push(b as char);
            } else {
                let start = self.pos - 1;
                let width = if b & 0xE0 == 0xC0 {
                    2
                } else if b & 0xF0 == 0xE0 {
                    3
                } else if b & 0xF8 == 0xF0 {
                    4
                } else {
                    return Err(SurveyError::ParseError("invalid utf8 byte".to_string()));
                };
                if start + width > self.bytes.len() {
                    return Err(SurveyError::ParseError("truncated utf8".to_string()));
                }
                let slice = std::str::from_utf8(&self.bytes[start..start + width])
                    .map_err(|_| SurveyError::ParseError("invalid utf8".to_string()))?;
                s.push_str(slice);
                self.pos = start + width;
            }
        }
        Err(SurveyError::ParseError("unterminated string".to_string()))
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let num_str = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| SurveyError::ParseError("invalid utf8 in number".to_string()))?;
        let val: f64 = num_str
            .parse()
            .map_err(|_| SurveyError::ParseError(format!("invalid JSON number '{num_str}'")))?;
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.expect_byte(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(SurveyError::ParseError(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
        Ok(JsonValue::Array(items))
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(SurveyError::ParseError(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
        Ok(JsonValue::Object(map))
    }
}
