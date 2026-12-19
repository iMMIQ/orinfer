//! Modern human-readable terminal formatting with automatic JSON fallback for pipes and `--json`.
use serde_json::Value;
use std::io::{IsTerminal, Write};

pub(crate) fn use_pretty(force_json: bool) -> bool {
    !force_json && std::io::stdout().is_terminal()
}

pub(crate) fn use_color() -> bool {
    std::io::stdout().is_terminal()
        && std::env::var_os("NO_COLOR").is_none()
        && std::env::var("TERM").map(|t| t != "dumb").unwrap_or(true)
}

pub(crate) fn style(code: &str, text: &str, color: bool) -> String {
    if color {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

pub(crate) fn fmt_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if v >= 100.0 {
        format!("{v:.0} {}", UNITS[i])
    } else if v >= 10.0 {
        format!("{v:.1} {}", UNITS[i])
    } else {
        format!("{v:.2} {}", UNITS[i])
    }
}

pub(crate) fn fmt_duration(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "-".into();
    }
    if seconds < 60.0 {
        return format!("{seconds:.0}s");
    }
    let total = seconds as u64;
    let m = total / 60;
    let s = total % 60;
    if m < 60 {
        format!("{m}m {s}s")
    } else {
        let h = m / 60;
        format!("{h}h {}m", m % 60)
    }
}

pub(crate) fn state_badge(state: &str, color: bool) -> String {
    match state {
        "ready" => style("1;32", "● READY", color),
        "loading" | "starting" => style("1;33", "◐ LOADING", color),
        "draining" => style("1;33", "◔ DRAINING", color),
        "batch" => style("1;36", "◈ BATCH", color),
        "failed" => style("1;31", "× FAILED", color),
        _ => style("2", "○ IDLE", color),
    }
}

fn visible_len(s: &str) -> usize {
    let mut len = 0usize;
    let mut bytes = s.bytes();
    while let Some(b) = bytes.next() {
        if b == 0x1b && bytes.next() == Some(b'[') {
            for c in bytes.by_ref() {
                if (0x40..=0x7e).contains(&c) {
                    break;
                }
            }
        } else if (b & 0xc0) != 0x80 {
            len += 1;
        }
    }
    len
}

pub(crate) struct Table {
    headers: Vec<String>,
    right_align: Vec<bool>,
    rows: Vec<Vec<String>>,
}

impl Table {
    pub(crate) fn new(headers: &[(&str, bool)]) -> Self {
        Self {
            headers: headers.iter().map(|(h, _)| (*h).to_owned()).collect(),
            right_align: headers.iter().map(|(_, r)| *r).collect(),
            rows: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, row: Vec<String>) {
        self.rows.push(row);
    }

    pub(crate) fn print(&self) {
        let color = use_color();
        let mut widths: Vec<usize> = self.headers.iter().map(|h| visible_len(h)).collect();
        for row in &self.rows {
            for (i, cell) in row.iter().enumerate() {
                if let Some(w) = widths.get_mut(i) {
                    *w = (*w).max(visible_len(cell));
                }
            }
        }
        let mut out = std::io::stdout().lock();
        let mut header_line = String::new();
        let mut sep_line = String::new();
        for (i, h) in self.headers.iter().enumerate() {
            if i > 0 {
                header_line.push_str("  ");
                sep_line.push_str("  ");
            }
            let w = widths[i];
            let pad = w.saturating_sub(visible_len(h));
            if self.right_align[i] {
                header_line.push_str(&" ".repeat(pad));
                header_line.push_str(&style("1;2", h, color));
            } else {
                header_line.push_str(&style("1;2", h, color));
                header_line.push_str(&" ".repeat(pad));
            }
            sep_line.push_str(&style("2", &"─".repeat(w), color));
        }
        let _ = writeln!(out, "{header_line}");
        let _ = writeln!(out, "{sep_line}");
        for row in &self.rows {
            let mut line = String::new();
            for (i, cell) in row.iter().enumerate() {
                if i > 0 {
                    line.push_str("  ");
                }
                let w = widths.get(i).copied().unwrap_or(0);
                let pad = w.saturating_sub(visible_len(cell));
                if *self.right_align.get(i).unwrap_or(&false) {
                    line.push_str(&" ".repeat(pad));
                    line.push_str(cell);
                } else {
                    line.push_str(cell);
                    line.push_str(&" ".repeat(pad));
                }
            }
            let _ = writeln!(out, "{line}");
        }
    }
}

pub(crate) fn print_model_list(value: &Value) {
    let color = use_color();
    let Some(items) = value.as_array() else {
        println!("{value}");
        return;
    };
    if items.is_empty() {
        println!(
            "{}",
            style(
                "2",
                "No models registered. Use `orinfer import <name> <path>` or `orinfer pull`.",
                color
            )
        );
        return;
    }
    let mut table = Table::new(&[
        ("MODEL", false),
        ("ARCHITECTURE", false),
        ("WEIGHTS", true),
        ("LOAD EST", true),
        ("CONTEXT", true),
        ("GRAPH", false),
    ]);
    for item in items {
        let name = item["name"].as_str().unwrap_or("-");
        let arch = item["architecture"].as_str().unwrap_or("-");
        let weights = item["weight_bytes"]
            .as_u64()
            .map(fmt_bytes)
            .unwrap_or_else(|| "-".into());
        let load = item["load_bytes"]
            .as_u64()
            .map(fmt_bytes)
            .unwrap_or_else(|| "-".into());
        let ctx = item["max_context"]
            .as_u64()
            .map(|c| c.to_string())
            .unwrap_or_else(|| "-".into());
        let graph = item["options"]["cuda_graph"].as_str().unwrap_or("-");
        table.push(vec![
            style("1;36", name, color),
            arch.into(),
            weights,
            load,
            ctx,
            graph.into(),
        ]);
    }
    table.print();
}

pub(crate) fn print_ps(value: &Value) {
    let color = use_color();
    let Some(items) = value.as_array() else {
        println!("{value}");
        return;
    };
    if items.is_empty() {
        println!("{}", style("2", "No active model workers loaded.", color));
        return;
    }
    let mut table = Table::new(&[
        ("MODEL", false),
        ("STATE", false),
        ("ACTIVE", true),
        ("EST MEM", true),
        ("IDLE", true),
        ("KEEP ALIVE", true),
        ("PID", true),
    ]);
    for item in items {
        let name = item["model"].as_str().unwrap_or("-");
        let st = item["state"].as_str().unwrap_or("idle");
        let active = item["active_requests"].as_u64().unwrap_or(0).to_string();
        let mem = item["estimated_load_bytes"]
            .as_u64()
            .map(fmt_bytes)
            .unwrap_or_else(|| "-".into());
        let idle = item["idle_s"]
            .as_f64()
            .map(fmt_duration)
            .unwrap_or_else(|| "-".into());
        let ka = item["keep_alive_s"]
            .as_u64()
            .map(|s| {
                if s == u64::MAX {
                    "forever".into()
                } else {
                    fmt_duration(s as f64)
                }
            })
            .unwrap_or_else(|| "-".into());
        let pid = item["pid"]
            .as_u64()
            .map(|p| p.to_string())
            .unwrap_or_else(|| "-".into());
        table.push(vec![
            style("1;36", name, color),
            state_badge(st, color),
            active,
            mem,
            idle,
            ka,
            pid,
        ]);
    }
    table.print();
}

pub(crate) fn print_show(value: &Value) {
    let color = use_color();
    let name = value["name"].as_str().unwrap_or("-");
    println!("{} {}", style("1;36", "◈", color), style("1", name, color));
    let fields: [(&str, String); 8] = [
        ("Path", value["path"].as_str().unwrap_or("-").into()),
        (
            "Architecture",
            value["architecture"].as_str().unwrap_or("-").into(),
        ),
        (
            "Execution Package",
            value["execution_package"].as_str().unwrap_or("-").into(),
        ),
        (
            "Weights",
            value["weight_bytes"]
                .as_u64()
                .map(fmt_bytes)
                .unwrap_or_else(|| "-".into()),
        ),
        (
            "Estimated Load",
            value["load_bytes"]
                .as_u64()
                .map(fmt_bytes)
                .unwrap_or_else(|| "-".into()),
        ),
        (
            "Max Context",
            value["max_context"]
                .as_u64()
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".into()),
        ),
        (
            "Graph / MTP",
            format!(
                "{} / {}",
                value["options"]["cuda_graph"].as_str().unwrap_or("-"),
                value["options"]["mtp_drafts"].as_str().unwrap_or("-")
            ),
        ),
        (
            "Prefix Cache",
            format!(
                "device {} MiB · cpu {} MiB",
                value["options"]["prefix_cache_mib"].as_u64().unwrap_or(0),
                value["options"]["kv_offload_mib"].as_u64().unwrap_or(0)
            ),
        ),
    ];
    for (k, v) in fields {
        println!("  {:18} {}", style("2", k, color), v);
    }
}

pub(crate) fn print_status_action(action: &str, value: &Value) {
    let color = use_color();
    let model = value["model"]
        .as_str()
        .or_else(|| value["name"].as_str())
        .or_else(|| value["removed"].as_str())
        .unwrap_or("-");
    let state = value["state"].as_str().unwrap_or(action);
    let pid_suffix = value["pid"]
        .as_u64()
        .map(|p| format!(" (pid {p})"))
        .unwrap_or_default();
    println!(
        "{} {} · {}{}",
        style("1;32", "✓", color),
        style("1", model, color),
        state,
        style("2", &pid_suffix, color)
    );
}

pub(crate) fn print_validate_model(value: &Value) {
    let color = use_color();
    let arch = value["architecture"].as_str().unwrap_or("-");
    let pkg = value["execution_package"].as_str().unwrap_or("-");
    let weights = value["weight_bytes"]
        .as_u64()
        .map(fmt_bytes)
        .unwrap_or_else(|| "-".into());
    let tensors = value["tensors"].as_u64().unwrap_or(0);
    let shards = value["shards"].as_u64().unwrap_or(0);
    println!(
        "{} {}",
        style("1;32", "✓ Model package verified", color),
        style("2", arch, color)
    );
    println!(
        "  Weights: {} ({} tensors / {} shards)",
        style("1", &weights, color),
        tensors,
        shards
    );
    println!("  Package: {}", style("2", pkg, color));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_len_strips_ansi_sequences() {
        let colored = style("1;32", "● READY", true);
        assert_eq!(visible_len(&colored), "● READY".chars().count());
    }

    #[test]
    fn formatters_render_compact_units() {
        assert_eq!(fmt_bytes(1024 * 1024 * 512), "512 MiB");
        assert_eq!(fmt_duration(45.0), "45s");
        assert_eq!(fmt_duration(185.0), "3m 5s");
        assert_eq!(fmt_duration(3720.0), "1h 2m");
    }
}
