//! Value and Markdown table formatting helpers for Nexar benchmarks.

#![allow(dead_code)]

use std::time::Duration;

/// Formats a byte count into a compact human-readable label.
#[must_use]
pub fn fmt_bytes(bytes: usize) -> String {
    const MIB: usize = 1024 * 1024;
    const KIB: usize = 1024;
    if bytes >= MIB && bytes.is_multiple_of(MIB) {
        format!("{} MiB", bytes / MIB)
    } else if bytes >= KIB && bytes.is_multiple_of(KIB) {
        format!("{} KiB", bytes / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats throughput in `MiB/s` for `bytes` transferred over `elapsed`.
#[must_use]
pub fn fmt_mib_per_sec(bytes: u64, elapsed: Duration) -> String {
    let secs = elapsed.as_secs_f64();
    if secs <= 0.0 {
        return "inf".to_owned();
    }
    let mib_s = (bytes as f64 / (1024.0 * 1024.0)) / secs;
    format!("{mib_s:.2}")
}

/// Formats throughput in `GB/s` (10^9 bytes/s) for `bytes` processed over `elapsed`.
#[must_use]
pub fn fmt_gb_per_sec(bytes: u64, elapsed: Duration) -> f64 {
    let secs = elapsed.as_secs_f64();
    if secs <= 0.0 {
        return 0.0;
    }
    (bytes as f64 / 1_000_000_000.0) / secs
}

/// Formats nanoseconds as microseconds with 1 decimal place.
#[must_use]
pub fn fmt_us(ns: u64) -> String {
    format!("{:.1}", ns as f64 / 1_000.0)
}

/// Formats nanoseconds as milliseconds with 3 decimal places.
#[must_use]
pub fn fmt_ms(ns: u64) -> String {
    format!("{:.3}", ns as f64 / 1_000_000.0)
}

/// Prints a titled, column-aligned Markdown table to stdout.
pub fn print_table(title: &str, headers: &[&str], rows: &[Vec<String>]) {
    println!("\n### {title}\n");
    let mut widths: Vec<usize> = headers.iter().map(|h| h.len()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if let Some(w) = widths.get_mut(i) {
                *w = (*w).max(cell.len());
            }
        }
    }
    let header_line: Vec<String> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| {
            format!(
                "{h:<width$}",
                width = widths.get(i).copied().unwrap_or(h.len())
            )
        })
        .collect();
    let sep_line: Vec<String> = widths.iter().map(|&w| "-".repeat(w.max(3))).collect();
    println!("| {} |", header_line.join(" | "));
    println!("| {} |", sep_line.join(" | "));
    for row in rows {
        let cells: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(i, cell)| {
                let w = widths.get(i).copied().unwrap_or(cell.len());
                if i == 0 {
                    format!("{cell:<w$}")
                } else {
                    format!("{cell:>w$}")
                }
            })
            .collect();
        println!("| {} |", cells.join(" | "));
    }
}
