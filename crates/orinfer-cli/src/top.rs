//! Lightweight zero-dependency ANSI terminal monitor (`orinfer top`) for SSH/headless hosts.
use crate::ui::{fmt_bytes, fmt_duration, state_badge, style};
use serde_json::Value;
use std::{
    collections::VecDeque,
    io::{IsTerminal, Write},
    path::Path,
    time::{Duration, Instant},
};

struct TerminalGuard {
    orig: Option<libc::termios>,
}

impl TerminalGuard {
    fn enter() -> Self {
        let mut orig = None;
        if std::io::stdin().is_terminal() {
            // SAFETY: zeroed termios is valid POD before tcgetattr populates it.
            let mut term: libc::termios = unsafe { std::mem::zeroed() };
            // SAFETY: tcgetattr reads stdin's terminal attributes into a valid pointer.
            if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut term) } == 0 {
                orig = Some(term);
                let mut raw = term;
                raw.c_lflag &= !(libc::ICANON | libc::ECHO);
                raw.c_cc[libc::VMIN] = 0;
                raw.c_cc[libc::VTIME] = 0;
                // SAFETY: tcsetattr applies modified termios to stdin.
                unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &raw) };
            }
        }
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
        let _ = out.flush();
        Self { orig }
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if let Some(orig) = self.orig {
            // SAFETY: restores the original termios saved in enter().
            unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &orig) };
        }
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(b"\x1b[?25h\x1b[?1049l");
        let _ = out.flush();
    }
}

fn term_size() -> (usize, usize) {
    // SAFETY: winsize is valid POD before ioctl populates it.
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    // SAFETY: ioctl(TIOCGWINSZ) writes terminal dimensions into a valid winsize pointer.
    if unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) } == 0
        && ws.ws_col > 20
        && ws.ws_row > 8
    {
        (ws.ws_col as usize, ws.ws_row as usize)
    } else {
        (100, 30)
    }
}

fn poll_key(timeout_ms: i32) -> Option<u8> {
    let mut pfd = libc::pollfd {
        fd: libc::STDIN_FILENO,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: pfd is a valid stack pollfd for STDIN_FILENO.
    let ret = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if ret > 0 && (pfd.revents & libc::POLLIN) != 0 {
        let mut byte = 0u8;
        // SAFETY: reads 1 byte from ready STDIN_FILENO.
        let n = unsafe { libc::read(libc::STDIN_FILENO, (&mut byte as *mut u8).cast(), 1) };
        if n == 1 {
            return Some(byte);
        }
    }
    None
}

fn sparkline(values: &VecDeque<f64>, width: usize) -> String {
    const BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if values.is_empty() || width == 0 {
        return "─".repeat(width.min(24));
    }
    let slice: Vec<f64> = values
        .iter()
        .rev()
        .take(width)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let max_v = slice.iter().copied().fold(1e-6_f64, f64::max);
    let mut s = String::with_capacity(slice.len() * 3);
    for v in slice {
        let idx = (((v / max_v).clamp(0.0, 1.0)) * 7.0).round() as usize;
        s.push(BLOCKS[idx.min(7)]);
    }
    s
}

fn progress_bar(ratio: f64, width: usize, color: bool) -> String {
    let clamped = ratio.clamp(0.0, 1.0);
    let filled = (clamped * width as f64).round() as usize;
    let empty = width.saturating_sub(filled);
    let bar_color = if clamped > 0.88 {
        "31"
    } else if clamped > 0.72 {
        "33"
    } else {
        "36"
    };
    format!(
        "[{}{}]",
        style(bar_color, &"█".repeat(filled), color),
        style("2", &"░".repeat(empty), color)
    )
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_owned()
    } else if max_chars <= 1 {
        "…".into()
    } else {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    }
}

pub(crate) struct FrameView<'a> {
    pub(crate) state: Option<&'a Value>,
    pub(crate) last_error: Option<&'a str>,
    pub(crate) target: &'a str,
    pub(crate) interval_ms: u64,
    pub(crate) paused: bool,
    pub(crate) tps_history: &'a VecDeque<f64>,
    pub(crate) width: usize,
    pub(crate) color: bool,
}

pub(crate) fn render_frame(view: &FrameView<'_>) -> String {
    let FrameView {
        state,
        last_error,
        target,
        interval_ms,
        paused,
        tps_history,
        width,
        color,
    } = *view;
    let mut buf = String::with_capacity(4096);
    let line_w = width.clamp(60, 140);
    let hr = style("2", &"─".repeat(line_w), color);

    let version = state
        .and_then(|s| s["version"].as_str())
        .unwrap_or(env!("CARGO_PKG_VERSION"));
    let mode = state.and_then(|s| s["mode"].as_str()).unwrap_or("offline");
    let pause_tag = if paused {
        style("1;33", " [PAUSED]", color)
    } else {
        String::new()
    };

    buf.push_str(&format!(
        "{} {}  {}  {}{}\r\n",
        style("1;36", "◈ ORINFER TOP", color),
        style("2", &format!("v{version}"), color),
        style("1", target, color),
        style(
            "2",
            &format!("mode={mode} · refresh={interval_ms}ms"),
            color
        ),
        pause_tag,
    ));
    buf.push_str(&format!("{hr}\r\n"));

    if let Some(err) = last_error {
        buf.push_str(&format!(
            "{} {}\r\n\r\n",
            style("1;31", "Disconnected:", color),
            err
        ));
    }

    if let Some(st) = state {
        // Unified / Host memory bar
        let sys = &st["system"];
        let total = sys["mem_total_bytes"].as_u64().unwrap_or(0);
        let used = sys["mem_used_bytes"].as_u64().unwrap_or(0);
        let avail = sys["mem_available_bytes"].as_u64().unwrap_or(0);
        let ratio = if total > 0 {
            used as f64 / total as f64
        } else {
            0.0
        };
        let bar_w = line_w.saturating_sub(48).clamp(16, 48);
        buf.push_str(&format!(
            "{} {} {:>5.1}%  {} / {} ({} free)\r\n",
            style("1", "MEMORY ", color),
            progress_bar(ratio, bar_w, color),
            ratio * 100.0,
            fmt_bytes(used),
            fmt_bytes(total),
            fmt_bytes(avail),
        ));

        // Telemetry KPIs
        let tel = &st["telemetry"];
        let m = &tel["measurements"];
        let active = tel["active_requests"].as_u64().unwrap_or(0);
        let queued = tel["queued_requests"].as_u64().unwrap_or(0);
        let gen_tok = m["generated_tokens_total"].as_u64().unwrap_or(0);
        let prompt_tok = m["prompt_tokens_total"].as_u64().unwrap_or(0);
        let cached_tok = m["cached_prompt_tokens_total"].as_u64().unwrap_or(0);
        let hit_pct = m["prefix_cache_hit_ratio"].as_f64().unwrap_or(0.0) * 100.0;
        let ttft_ms = m["ttft_avg_ms"].as_f64().unwrap_or(0.0);
        let cur_tps = tps_history.back().copied().unwrap_or(0.0);

        buf.push_str(&format!(
            "{} active={} queued={}  gen={} tok  prompt={} (cached {} · {:.1}%)  avg_ttft={:.0}ms\r\n",
            style("1", "ENGINE ", color),
            style(if active > 0 { "1;36" } else { "0" }, &active.to_string(), color),
            queued,
            gen_tok,
            prompt_tok,
            cached_tok,
            hit_pct,
            ttft_ms,
        ));
        buf.push_str(&format!(
            "{} {:>6.1} tok/s  {}\r\n",
            style("1", "DECODE ", color),
            cur_tps,
            style("36", &sparkline(tps_history, 36), color),
        ));
        buf.push_str(&format!("{hr}\r\n"));

        // Model table
        let header_row = format!(
            "{:<26} {:<10} {:<12} {:>8} {:>10} {:>6} {:>7} {:>8}",
            "MODEL", "TASK", "STATE", "CTX", "WEIGHTS", "ACT", "IDLE", "PID",
        );
        buf.push_str(&format!("{}\r\n", style("1;2", &header_row, color)));
        if let Some(models) = st["models"].as_array() {
            if models.is_empty() {
                buf.push_str(&format!(
                    "{}\r\n",
                    style("2", "  (no models registered)", color)
                ));
            } else {
                for model in models {
                    let id = truncate(model["id"].as_str().unwrap_or("-"), 25);
                    let task = model["task"].as_str().unwrap_or("-");
                    let state_str = model["state"].as_str().unwrap_or("idle");
                    let ctx = model["max_context"]
                        .as_u64()
                        .map(|v| {
                            if v >= 1024 {
                                format!("{}K", v / 1024)
                            } else {
                                v.to_string()
                            }
                        })
                        .unwrap_or_else(|| "-".into());
                    let weights = model["weight_bytes"]
                        .as_u64()
                        .map(fmt_bytes)
                        .unwrap_or_else(|| "-".into());
                    let act = model["active_requests"].as_u64().unwrap_or(0);
                    let idle = model["idle_s"]
                        .as_f64()
                        .map(fmt_duration)
                        .unwrap_or_else(|| "-".into());
                    let pid = model["pid"]
                        .as_u64()
                        .map(|p| p.to_string())
                        .unwrap_or_else(|| "-".into());
                    let badge_raw = match state_str {
                        "ready" => "● READY",
                        "loading" | "starting" => "◐ LOADING",
                        "draining" => "◔ DRAINING",
                        "batch" => "◈ BATCH",
                        "failed" => "× FAILED",
                        _ => "○ IDLE",
                    };
                    let badge_pad = " ".repeat(12usize.saturating_sub(badge_raw.chars().count()));
                    let id_pad = " ".repeat(26usize.saturating_sub(id.chars().count()));
                    buf.push_str(&format!(
                        "{}{} {:<10} {}{} {:>8} {:>10} {:>6} {:>7} {:>8}\r\n",
                        style("1;36", &id, color),
                        id_pad,
                        task,
                        state_badge(state_str, color),
                        badge_pad,
                        ctx,
                        weights,
                        act,
                        idle,
                        pid,
                    ));
                }
            }
        }
    }

    buf.push_str(&format!("\r\n{hr}\r\n"));
    buf.push_str(&style(
        "2",
        "Keys: [q] quit  [r] refresh  [p] pause  [+/-] interval",
        color,
    ));
    buf
}

pub(crate) fn run(
    data_dir: &Path,
    url: Option<&str>,
    interval_ms: u64,
    once: bool,
) -> Result<(), String> {
    let target = url
        .map(str::to_owned)
        .unwrap_or_else(|| format!("unix:{}", data_dir.display()));
    if once || !std::io::stdout().is_terminal() {
        let state = orinfer_api::manager::client::fetch_ui_state(data_dir, url)?;
        let empty = VecDeque::new();
        let frame = render_frame(&FrameView {
            state: Some(&state),
            last_error: None,
            target: &target,
            interval_ms,
            paused: false,
            tps_history: &empty,
            width: term_size().0,
            color: crate::ui::use_color(),
        });
        println!("{}", frame.replace("\r\n", "\n"));
        return Ok(());
    }

    let _guard = TerminalGuard::enter();
    let mut interval = interval_ms.clamp(250, 5000);
    let mut paused = false;
    let mut last_state: Option<Value> = None;
    let mut last_error: Option<String> = None;
    let mut prev_gen: Option<(Instant, u64)> = None;
    let mut tps_history: VecDeque<f64> = VecDeque::with_capacity(64);
    let mut last_poll = Instant::now() - Duration::from_secs(60);

    loop {
        if !paused && last_poll.elapsed() >= Duration::from_millis(interval) {
            last_poll = Instant::now();
            match orinfer_api::manager::client::fetch_ui_state(data_dir, url) {
                Ok(state) => {
                    let gen_tok = state["telemetry"]["measurements"]["generated_tokens_total"]
                        .as_u64()
                        .unwrap_or(0);
                    let now = Instant::now();
                    let tps = if let Some((pt, pg)) = prev_gen {
                        let dt = now.duration_since(pt).as_secs_f64();
                        if dt > 0.05 && gen_tok >= pg {
                            (gen_tok - pg) as f64 / dt
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    prev_gen = Some((now, gen_tok));
                    if tps_history.len() >= 60 {
                        tps_history.pop_front();
                    }
                    tps_history.push_back(tps);
                    last_state = Some(state);
                    last_error = None;
                }
                Err(err) => {
                    last_error = Some(err);
                }
            }

            let (w, _) = term_size();
            let frame = render_frame(&FrameView {
                state: last_state.as_ref(),
                last_error: last_error.as_deref(),
                target: &target,
                interval_ms: interval,
                paused,
                tps_history: &tps_history,
                width: w,
                color: true,
            });
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(b"\x1b[H\x1b[J");
            let _ = out.write_all(frame.as_bytes());
            let _ = out.flush();
        }

        if let Some(key) = poll_key(100) {
            match key {
                b'q' | b'Q' | 3 | 27 => break,
                b'r' | b'R' => {
                    last_poll = Instant::now() - Duration::from_secs(60);
                }
                b'p' | b'P' | b' ' => {
                    paused = !paused;
                    let (w, _) = term_size();
                    let frame = render_frame(&FrameView {
                        state: last_state.as_ref(),
                        last_error: last_error.as_deref(),
                        target: &target,
                        interval_ms: interval,
                        paused,
                        tps_history: &tps_history,
                        width: w,
                        color: true,
                    });
                    let mut out = std::io::stdout().lock();
                    let _ = out.write_all(b"\x1b[H\x1b[J");
                    let _ = out.write_all(frame.as_bytes());
                    let _ = out.flush();
                }
                b'+' | b'=' => {
                    interval = interval.saturating_sub(250).max(250);
                }
                b'-' | b'_' => {
                    interval = (interval + 250).min(5000);
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn render_frame_formats_memory_and_models() {
        let state = json!({
            "version": "0.5.5",
            "mode": "single_chat",
            "system": {
                "mem_total_bytes": 64u64 << 30,
                "mem_used_bytes": 24u64 << 30,
                "mem_available_bytes": 40u64 << 30
            },
            "models": [{
                "id": "qwen3.8-27b",
                "task": "vision",
                "state": "ready",
                "max_context": 262144,
                "weight_bytes": 16u64 << 30,
                "active_requests": 2,
                "pid": 12345
            }],
            "telemetry": {
                "active_requests": 2,
                "queued_requests": 0,
                "measurements": {
                    "generated_tokens_total": 1200,
                    "prompt_tokens_total": 4000,
                    "cached_prompt_tokens_total": 3200,
                    "prefix_cache_hit_ratio": 0.8,
                    "ttft_avg_ms": 185.0
                }
            }
        });
        let mut hist = VecDeque::new();
        hist.push_back(12.0);
        hist.push_back(45.5);
        let frame = render_frame(&FrameView {
            state: Some(&state),
            last_error: None,
            target: "http://127.0.0.1:8088",
            interval_ms: 1000,
            paused: false,
            tps_history: &hist,
            width: 100,
            color: false,
        });
        assert!(frame.contains("ORINFER TOP"));
        assert!(frame.contains("qwen3.8-27b"));
        assert!(frame.contains("45.5 tok/s"));
        assert!(frame.contains("80.0%"));
    }
}
