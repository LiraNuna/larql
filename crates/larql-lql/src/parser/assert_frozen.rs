//! `ASSERT FROZEN [LAYERS <spec>] [EMBEDDINGS] [NORMS] [SHORT_CONV] [BALLAST]
//!   [ATTN LAYERS <spec>] [FFN LAYERS <spec>] [HEADS (L<l>.H<h>, ...)] [KV (L<l>.KV<k>, ...)]
//!   [TENSORS ("<name>", ...)] [TOL <f>];`

use larql_vindex::format::vindex3::knowledge::FrozenSpec;

use super::{ParseError, Parser};
use crate::ast::Statement;
use crate::lexer::{Keyword, Token};

const TOPIC: &str = "ASSERT FROZEN";

fn is_word(tok: &Token, word: &str) -> bool {
    matches!(tok, Token::Ident(s) if s.eq_ignore_ascii_case(word))
}

impl Parser {
    pub(crate) fn parse_assert(&mut self) -> Result<Statement, ParseError> {
        self.advance(); // consume ASSERT
        if !is_word(&self.peek(), "FROZEN") {
            return Err(self.expected_one_of("ASSERT", &["FROZEN"], TOPIC));
        }
        self.advance(); // consume FROZEN

        let mut spec = FrozenSpec::default();
        let mut saw_clause = false;

        loop {
            if self.check_keyword(Keyword::Layers) || self.check_keyword(Keyword::Layer) {
                let is_single = self.check_keyword(Keyword::Layer);
                self.advance();
                if is_single {
                    spec.layers.push(self.expect_u32()? as usize);
                } else {
                    spec.layers.extend(self.parse_frozen_layer_list()?);
                }
                saw_clause = true;
            } else if self.check_keyword(Keyword::Embeddings) || is_word(&self.peek(), "EMBEDDING")
            {
                self.advance();
                spec.embeddings = true;
                saw_clause = true;
            } else if is_word(&self.peek(), "NORMS") || is_word(&self.peek(), "NORM") {
                self.advance();
                spec.norms = true;
                saw_clause = true;
            } else if is_word(&self.peek(), "SHORT_CONV") || is_word(&self.peek(), "SHORTCONV") {
                self.advance();
                spec.short_conv = true;
                saw_clause = true;
            } else if is_word(&self.peek(), "BALLAST") {
                self.advance();
                spec.ballast = true;
                saw_clause = true;
            } else if is_word(&self.peek(), "ATTN") || self.check_keyword(Keyword::Attention) {
                self.advance();
                if self.check_keyword(Keyword::Layer) {
                    self.advance();
                    spec.attn_layers.push(self.expect_u32()? as usize);
                } else {
                    if self.check_keyword(Keyword::Layers) {
                        self.advance();
                    }
                    spec.attn_layers.extend(self.parse_frozen_layer_list()?);
                }
                saw_clause = true;
            } else if is_word(&self.peek(), "FFN") {
                self.advance();
                if self.check_keyword(Keyword::Layer) {
                    self.advance();
                    spec.ffn_layers.push(self.expect_u32()? as usize);
                } else {
                    if self.check_keyword(Keyword::Layers) {
                        self.advance();
                    }
                    spec.ffn_layers.extend(self.parse_frozen_layer_list()?);
                }
                saw_clause = true;
            } else if is_word(&self.peek(), "HEADS") || is_word(&self.peek(), "HEAD") {
                self.advance();
                spec.heads.extend(self.parse_layer_unit_pairs('H')?);
                saw_clause = true;
            } else if is_word(&self.peek(), "KV") || is_word(&self.peek(), "KV_GROUPS") {
                self.advance();
                spec.kv_groups.extend(self.parse_layer_unit_pairs('K')?);
                saw_clause = true;
            } else if is_word(&self.peek(), "TENSORS") || is_word(&self.peek(), "TENSOR") {
                self.advance();
                if matches!(self.peek(), Token::LParen) {
                    self.advance();
                    if !matches!(self.peek(), Token::RParen) {
                        loop {
                            spec.tensors.push(self.expect_string()?);
                            if matches!(self.peek(), Token::Comma) {
                                self.advance();
                                if matches!(self.peek(), Token::RParen) {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.peek(), Token::RParen) {
                        return Err(ParseError(
                            "ASSERT FROZEN: expected `)` closing TENSORS list".into(),
                        ));
                    }
                    self.advance();
                } else {
                    spec.tensors.push(self.expect_string()?);
                }
                saw_clause = true;
            } else if is_word(&self.peek(), "TOL") {
                self.advance();
                let mut tol = match self.peek() {
                    Token::NumberLit(v) => {
                        self.advance();
                        v
                    }
                    Token::IntegerLit(v) => {
                        self.advance();
                        v as f64
                    }
                    other => {
                        return Err(ParseError(format!(
                            "ASSERT FROZEN TOL expects a non-negative number, got {other:?}"
                        )));
                    }
                };
                if is_word(&self.peek(), "e") {
                    self.advance();
                    let neg = matches!(self.peek(), Token::Dash);
                    if neg {
                        self.advance();
                    }
                    let exp = self.expect_u32()? as i32;
                    let signed_exp = if neg { -exp } else { exp };
                    tol *= 10f64.powi(signed_exp);
                } else if let Token::Ident(s) = self.peek() {
                    if let Some(rest) = s.strip_prefix('e').or_else(|| s.strip_prefix('E')) {
                        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                            let exp: i32 = rest.parse().map_err(|_| {
                                ParseError(format!("ASSERT FROZEN TOL invalid exponent `{s}`"))
                            })?;
                            self.advance();
                            tol *= 10f64.powi(exp);
                        }
                    }
                }
                if !tol.is_finite() || tol < 0.0 {
                    return Err(ParseError(
                        "ASSERT FROZEN TOL must be finite and non-negative".into(),
                    ));
                }
                spec.tol = tol;
            } else {
                break;
            }
        }

        if !saw_clause {
            return Err(self.expected_one_of(
                "ASSERT FROZEN",
                &[
                    "LAYERS",
                    "EMBEDDINGS",
                    "NORMS",
                    "SHORT_CONV",
                    "BALLAST",
                    "ATTN",
                    "FFN",
                    "HEADS",
                    "KV",
                    "TENSORS",
                ],
                TOPIC,
            ));
        }

        self.eat_semicolon();
        Ok(Statement::AssertFrozen { spec })
    }

    fn parse_frozen_layer_list(&mut self) -> Result<Vec<usize>, ParseError> {
        if matches!(self.peek(), Token::LParen) {
            self.advance();
            let mut out = Vec::new();
            if !matches!(self.peek(), Token::RParen) {
                loop {
                    let lo = self.expect_u32()? as usize;
                    if matches!(self.peek(), Token::Dash) {
                        self.advance();
                        let hi = self.expect_u32()? as usize;
                        if hi < lo {
                            return Err(ParseError(format!(
                                "ASSERT FROZEN: invalid layer range {lo}-{hi}"
                            )));
                        }
                        out.extend(lo..=hi);
                    } else if matches!(self.peek(), Token::DotDot) {
                        self.advance();
                        let hi = self.expect_u32()? as usize;
                        if hi <= lo {
                            return Err(ParseError(format!(
                                "ASSERT FROZEN: empty layer range {lo}..{hi}"
                            )));
                        }
                        out.extend(lo..hi);
                    } else if matches!(self.peek(), Token::DotDotEq) {
                        self.advance();
                        let hi = self.expect_u32()? as usize;
                        if hi < lo {
                            return Err(ParseError(format!(
                                "ASSERT FROZEN: invalid layer range {lo}..={hi}"
                            )));
                        }
                        out.extend(lo..=hi);
                    } else {
                        out.push(lo);
                    }
                    if matches!(self.peek(), Token::Comma) {
                        self.advance();
                        if matches!(self.peek(), Token::RParen) {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            if !matches!(self.peek(), Token::RParen) {
                return Err(ParseError(
                    "ASSERT FROZEN: expected `)` closing layer list".into(),
                ));
            }
            self.advance();
            if out.is_empty() {
                return Err(ParseError("ASSERT FROZEN: empty layer list".into()));
            }
            return Ok(out);
        }

        let lo = self.expect_u32()? as usize;
        if matches!(self.peek(), Token::Dash) {
            self.advance();
            let hi = self.expect_u32()? as usize;
            if hi < lo {
                return Err(ParseError(format!(
                    "ASSERT FROZEN: invalid layer range {lo}-{hi}"
                )));
            }
            Ok((lo..=hi).collect())
        } else if matches!(self.peek(), Token::DotDot) {
            self.advance();
            let hi = self.expect_u32()? as usize;
            if hi <= lo {
                return Err(ParseError(format!(
                    "ASSERT FROZEN: empty layer range {lo}..{hi}"
                )));
            }
            Ok((lo..hi).collect())
        } else if matches!(self.peek(), Token::DotDotEq) {
            self.advance();
            let hi = self.expect_u32()? as usize;
            if hi < lo {
                return Err(ParseError(format!(
                    "ASSERT FROZEN: invalid layer range {lo}..={hi}"
                )));
            }
            Ok((lo..=hi).collect())
        } else {
            Ok(vec![lo])
        }
    }

    fn parse_layer_unit_pairs(
        &mut self,
        unit_kind: char,
    ) -> Result<Vec<(usize, usize)>, ParseError> {
        if matches!(self.peek(), Token::LParen) {
            self.advance();
            let mut out = Vec::new();
            if !matches!(self.peek(), Token::RParen) {
                loop {
                    out.push(self.parse_one_layer_unit(unit_kind)?);
                    if matches!(self.peek(), Token::Comma) {
                        self.advance();
                        if matches!(self.peek(), Token::RParen) {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            if !matches!(self.peek(), Token::RParen) {
                return Err(ParseError(
                    "ASSERT FROZEN: expected `)` closing head/KV list".into(),
                ));
            }
            self.advance();
            if out.is_empty() {
                return Err(ParseError("ASSERT FROZEN: empty head/KV list".into()));
            }
            Ok(out)
        } else {
            Ok(vec![self.parse_one_layer_unit(unit_kind)?])
        }
    }

    /// Parses `L22.H12` / `L22.KV3` (or quoted `"L22.H12"`).
    fn parse_one_layer_unit(&mut self, unit_kind: char) -> Result<(usize, usize), ParseError> {
        let label = if unit_kind == 'H' {
            "L<layer>.H<head>"
        } else {
            "L<layer>.KV<group>"
        };
        if let Token::StringLit(s) = self.peek() {
            self.advance();
            return parse_layer_unit_str(&s, unit_kind).ok_or_else(|| {
                ParseError(format!("ASSERT FROZEN: invalid `{s}` (expected {label})"))
            });
        }
        let layer_tok = match self.peek() {
            Token::Ident(s) => {
                self.advance();
                s
            }
            other => {
                return Err(ParseError(format!(
                    "ASSERT FROZEN: expected {label}, got {other:?}"
                )));
            }
        };
        if !matches!(self.peek(), Token::Dot) {
            return Err(ParseError(format!(
                "ASSERT FROZEN: expected `.` in {label} after `{layer_tok}`"
            )));
        }
        self.advance(); // consume '.'
        let unit_tok = match self.peek() {
            Token::Ident(s) => {
                self.advance();
                s
            }
            other => {
                return Err(ParseError(format!(
                    "ASSERT FROZEN: expected unit after `{layer_tok}.` ({label}), got {other:?}"
                )));
            }
        };
        let combined = format!("{layer_tok}.{unit_tok}");
        parse_layer_unit_str(&combined, unit_kind).ok_or_else(|| {
            ParseError(format!(
                "ASSERT FROZEN: invalid `{combined}` (expected {label})"
            ))
        })
    }
}

fn parse_layer_unit_str(s: &str, unit_kind: char) -> Option<(usize, usize)> {
    let (lhs, rhs) = s.trim().split_once('.')?;
    let l_str = lhs.strip_prefix('L').or_else(|| lhs.strip_prefix('l'))?;
    let layer: usize = l_str.parse().ok()?;
    let u_str = if unit_kind == 'H' {
        rhs.strip_prefix('H').or_else(|| rhs.strip_prefix('h'))?
    } else {
        rhs.strip_prefix("KV")
            .or_else(|| rhs.strip_prefix("kv"))
            .or_else(|| rhs.strip_prefix("Kv"))
            .or_else(|| rhs.strip_prefix('K'))
            .or_else(|| rhs.strip_prefix('k'))?
    };
    let unit: usize = u_str.parse().ok()?;
    Some((layer, unit))
}
