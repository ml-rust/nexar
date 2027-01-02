//! Validated hierarchical relay topics and wildcard subscription filters.

use std::fmt;
use std::str::FromStr;

use nexar_core::{NexarError, Result};

/// Maximum permitted encoded byte length of a [`Topic`] or [`TopicFilter`].
pub const MAX_TOPIC_BYTES: usize = 256;

/// Maximum permitted number of `/`-delimited segments in a [`Topic`] or [`TopicFilter`].
pub const MAX_TOPIC_SEGMENTS: usize = 32;

/// Validated hierarchical topic string composed of non-empty ASCII segments separated by `/`.
///
/// Wildcard characters (`+`, `*`, `#`), whitespace, control bytes, non-ASCII bytes, and
/// empty segments (including leading or trailing `/`) are rejected.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Topic {
    raw: String,
    segments: Vec<String>,
}

impl Topic {
    /// Parses and validates a hierarchical topic string.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `input` is empty, exceeds
    /// [`MAX_TOPIC_BYTES`] or [`MAX_TOPIC_SEGMENTS`], contains invalid characters,
    /// or has empty or wildcard segments.
    pub fn parse(input: &str) -> Result<Self> {
        check_topic_bounds(input, "topic")?;
        let mut segments = Vec::new();
        for part in input.split('/') {
            validate_literal_segment(part, input, "topic")?;
            segments.push(part.to_owned());
        }
        if segments.len() > MAX_TOPIC_SEGMENTS {
            return Err(NexarError::InvalidConfig(format!(
                "topic '{input}' has {} segments, exceeding max {MAX_TOPIC_SEGMENTS}",
                segments.len()
            )));
        }
        Ok(Self {
            raw: input.to_owned(),
            segments,
        })
    }

    /// Returns the canonical `/`-separated topic string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// Returns the parsed segments of this topic.
    #[must_use]
    pub fn segments(&self) -> &[String] {
        &self.segments
    }

    /// Returns the encoded byte length of this topic.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.raw.len()
    }
}

impl fmt::Display for Topic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.raw)
    }
}

impl FromStr for Topic {
    type Err = NexarError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

/// Segment pattern inside a [`TopicFilter`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum FilterSegment {
    /// Matches one exact literal segment.
    Exact(String),
    /// Matches any single segment (`+`, or non-trailing `*`).
    SingleWild,
    /// Matches zero or more trailing segments (`#`, or trailing `*`).
    MultiTail,
}

/// Validated subscription filter supporting exact segments and hierarchical wildcards.
///
/// Wildcard rules:
/// - `+`: single-segment wildcard allowed at any position. Matches exactly one segment.
/// - `#`: multi-segment wildcard allowed only as the final segment. Matches zero or more segments.
/// - `*`: matches exactly one segment when non-trailing, and zero or more trailing segments
///   when placed as the final segment.
///
/// Wildcard characters cannot be mixed with literal characters inside a single segment.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TopicFilter {
    raw: String,
    segments: Vec<FilterSegment>,
    has_wildcard: bool,
}

impl TopicFilter {
    /// Parses and validates a hierarchical topic subscription filter.
    ///
    /// # Errors
    ///
    /// Returns [`NexarError::InvalidConfig`] if `input` is empty, exceeds
    /// [`MAX_TOPIC_BYTES`] or [`MAX_TOPIC_SEGMENTS`], contains invalid characters,
    /// places `#` before the final segment, or mixes wildcards with literal text.
    pub fn parse(input: &str) -> Result<Self> {
        check_topic_bounds(input, "topic filter")?;
        let parts: Vec<&str> = input.split('/').collect();
        if parts.len() > MAX_TOPIC_SEGMENTS {
            return Err(NexarError::InvalidConfig(format!(
                "topic filter '{input}' has {} segments, exceeding max {MAX_TOPIC_SEGMENTS}",
                parts.len()
            )));
        }

        let last_idx = parts.len().saturating_sub(1);
        let mut segments = Vec::with_capacity(parts.len());
        let mut has_wildcard = false;

        for (idx, part) in parts.iter().enumerate() {
            let is_last = idx == last_idx;
            match *part {
                "+" => {
                    has_wildcard = true;
                    segments.push(FilterSegment::SingleWild);
                }
                "#" => {
                    if !is_last {
                        return Err(NexarError::InvalidConfig(format!(
                            "topic filter '{input}' places '#' before final segment; move '#' to end"
                        )));
                    }
                    has_wildcard = true;
                    segments.push(FilterSegment::MultiTail);
                }
                "*" => {
                    has_wildcard = true;
                    if is_last {
                        segments.push(FilterSegment::MultiTail);
                    } else {
                        segments.push(FilterSegment::SingleWild);
                    }
                }
                lit => {
                    validate_literal_segment(lit, input, "topic filter")?;
                    segments.push(FilterSegment::Exact(lit.to_owned()));
                }
            }
        }

        Ok(Self {
            raw: input.to_owned(),
            segments,
            has_wildcard,
        })
    }

    /// Creates an exact-match [`TopicFilter`] from a validated [`Topic`].
    #[must_use]
    pub fn exact(topic: &Topic) -> Self {
        let segments = topic
            .segments
            .iter()
            .map(|s| FilterSegment::Exact(s.clone()))
            .collect();
        Self {
            raw: topic.raw.clone(),
            segments,
            has_wildcard: false,
        }
    }

    /// Returns the canonical filter string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.raw
    }

    /// Returns `true` if this filter contains any wildcard segment (`+`, `*`, or `#`).
    #[must_use]
    pub const fn is_wildcard(&self) -> bool {
        self.has_wildcard
    }

    /// Returns `true` if this filter matches `topic`.
    #[must_use]
    pub fn matches(&self, topic: &Topic) -> bool {
        let mut topic_iter = topic.segments.iter();
        for pat in &self.segments {
            match pat {
                FilterSegment::MultiTail => return true,
                FilterSegment::SingleWild => {
                    if topic_iter.next().is_none() {
                        return false;
                    }
                }
                FilterSegment::Exact(expected) => match topic_iter.next() {
                    Some(actual) if actual == expected => {}
                    _ => return false,
                },
            }
        }
        topic_iter.next().is_none()
    }
}

impl fmt::Display for TopicFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.raw)
    }
}

impl FromStr for TopicFilter {
    type Err = NexarError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

fn check_topic_bounds(input: &str, label: &str) -> Result<()> {
    if input.is_empty() {
        return Err(NexarError::InvalidConfig(format!(
            "{label} must not be empty; provide ASCII segments separated by '/'"
        )));
    }
    if input.len() > MAX_TOPIC_BYTES {
        return Err(NexarError::InvalidConfig(format!(
            "{label} length {} exceeds max {MAX_TOPIC_BYTES} bytes",
            input.len()
        )));
    }
    if !input.is_ascii() {
        return Err(NexarError::InvalidConfig(format!(
            "{label} '{input}' contains non-ASCII bytes; use printable ASCII only"
        )));
    }
    Ok(())
}

fn validate_literal_segment(seg: &str, full: &str, label: &str) -> Result<()> {
    if seg.is_empty() {
        return Err(NexarError::InvalidConfig(format!(
            "{label} '{full}' contains an empty segment"
        )));
    }
    for byte in seg.bytes() {
        if !(0x21..=0x7E).contains(&byte) {
            return Err(NexarError::InvalidConfig(format!(
                "{label} '{full}' contains invalid ASCII byte 0x{byte:02x}"
            )));
        }
        if matches!(byte, b'+' | b'*' | b'#') {
            return Err(NexarError::InvalidConfig(format!(
                "{label} '{full}' contains wildcard byte '{}' inside literal segment '{seg}'",
                char::from(byte)
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use super::*;

    #[test]
    fn topic_accepts_valid_hierarchy_and_rejects_bad_inputs() {
        let topic = Topic::parse("cluster/us-east/jobs/42").unwrap();
        assert_eq!(topic.as_str(), "cluster/us-east/jobs/42");
        assert_eq!(topic.segments().len(), 4);

        for bad in [
            "", "/a", "a/", "a//b", "a/+/b", "a/*/b", "a/#", "a/b c", "a/\n", "a/é",
        ] {
            assert!(Topic::parse(bad).is_err(), "expected error for '{bad}'");
        }

        let too_long = "a".repeat(MAX_TOPIC_BYTES + 1);
        assert!(Topic::parse(&too_long).is_err());

        let exact_max = "a".repeat(MAX_TOPIC_BYTES);
        assert!(Topic::parse(&exact_max).is_ok());

        let too_many = vec!["s"; MAX_TOPIC_SEGMENTS + 1].join("/");
        assert!(Topic::parse(&too_many).is_err());
    }

    #[test]
    fn filter_exact_and_single_segment_wildcards() {
        let exact = TopicFilter::parse("a/b/c").unwrap();
        assert!(!exact.is_wildcard());
        assert!(exact.matches(&Topic::parse("a/b/c").unwrap()));
        assert!(!exact.matches(&Topic::parse("a/b").unwrap()));
        assert!(!exact.matches(&Topic::parse("a/b/c/d").unwrap()));

        let plus = TopicFilter::parse("a/+/c").unwrap();
        assert!(plus.is_wildcard());
        assert!(plus.matches(&Topic::parse("a/x/c").unwrap()));
        assert!(!plus.matches(&Topic::parse("a/x/y/c").unwrap()));
        assert!(!plus.matches(&Topic::parse("a/c").unwrap()));

        let star_mid = TopicFilter::parse("a/*/c").unwrap();
        assert!(star_mid.is_wildcard());
        assert!(star_mid.matches(&Topic::parse("a/x/c").unwrap()));
        assert!(!star_mid.matches(&Topic::parse("a/x/y/c").unwrap()));
    }

    #[test]
    fn filter_trailing_multi_segment_wildcards() {
        let hash = TopicFilter::parse("events/#").unwrap();
        assert!(hash.matches(&Topic::parse("events").unwrap()));
        assert!(hash.matches(&Topic::parse("events/node1").unwrap()));
        assert!(hash.matches(&Topic::parse("events/node1/gpu/0").unwrap()));
        assert!(!hash.matches(&Topic::parse("metrics/node1").unwrap()));

        let star_tail = TopicFilter::parse("events/*").unwrap();
        assert!(star_tail.matches(&Topic::parse("events").unwrap()));
        assert!(star_tail.matches(&Topic::parse("events/node1").unwrap()));
        assert!(star_tail.matches(&Topic::parse("events/node1/gpu/0").unwrap()));
        assert!(!star_tail.matches(&Topic::parse("other/node1").unwrap()));

        let catch_all = TopicFilter::parse("#").unwrap();
        assert!(catch_all.matches(&Topic::parse("anything/here").unwrap()));

        assert!(TopicFilter::parse("a/#/b").is_err());
        assert!(TopicFilter::parse("a/foo*/b").is_err());
        assert!(TopicFilter::parse("a/foo+").is_err());
    }
}
