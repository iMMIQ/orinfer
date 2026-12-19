use std::path::{Path, PathBuf};

use clap::Subcommand;
use orinfer_api::manager::{WorkerOptions, client};
use serde_json::{Map, Value, json};

use crate::args::{parse_keep_alive, parse_request_defaults};
use crate::{print_json, top, ui};

#[derive(Subcommand)]
pub(crate) enum Command {
    /// Install a native hf://owner/model or ms://owner/model snapshot.
    Pull {
        source: String,
        #[arg(long)]
        name: String,
        #[arg(long)]
        revision: Option<String>,
        /// Matching execution archive URL/path when it is not already installed.
        #[arg(long)]
        package: Option<String>,
        #[arg(long, value_parser = parse_worker_options)]
        options: Option<Box<WorkerOptions>>,
    },
    /// Register an existing native model without copying its weights.
    Import {
        name: String,
        path: PathBuf,
        #[arg(long, value_parser = parse_worker_options)]
        options: Option<Box<WorkerOptions>>,
    },
    /// List registered models on disk.
    List,
    /// List loaded model workers.
    Ps,
    /// Show a registered model and its execution profile.
    Show { name: String },
    /// Load a model before the first request.
    Load {
        name: String,
        #[arg(long, value_parser = parse_keep_alive)]
        keep_alive: Option<u64>,
    },
    /// Drain and unload a model, keeping its files.
    Stop {
        name: String,
        #[arg(long)]
        force: bool,
    },
    /// Remove a model registration, keeping externally owned files.
    Rm { name: String },
    /// Chat interactively or translate a prompt/stdin using a registered or remote model.
    Run {
        name: String,
        prompt: Option<String>,
        /// Optional HTTP base URL (e.g. http://127.0.0.1:8088); defaults to local control socket.
        #[arg(long)]
        url: Option<String>,
        /// Hide streamed reasoning_content tokens in terminal output.
        #[arg(long)]
        no_thinking: bool,
        #[arg(long, default_value = "{}", value_parser = parse_request_defaults)]
        params: Map<String, Value>,
    },
    /// Live terminal monitor for models, unified memory, throughput, and prefix cache.
    Top {
        /// Optional HTTP base URL (e.g. http://127.0.0.1:8088); defaults to local control socket.
        #[arg(long)]
        url: Option<String>,
        /// Refresh interval in milliseconds (250..5000).
        #[arg(long, default_value_t = 1000)]
        interval_ms: u64,
        /// Render one snapshot and exit.
        #[arg(long)]
        once: bool,
    },
    /// Transcribe an audio file with a registered ASR model.
    Transcribe {
        name: String,
        input: PathBuf,
        #[arg(long)]
        language: Option<String>,
        #[arg(long)]
        prompt: Option<String>,
    },
    /// Show recent worker log output.
    Logs {
        name: String,
        #[arg(long, default_value_t = 100)]
        tail: usize,
    },
}

fn parse_worker_options(value: &str) -> Result<Box<WorkerOptions>, serde_json::Error> {
    serde_json::from_str(value)
}

pub(crate) fn run(command: Command, data_dir: &Path, force_json: bool) -> Result<(), String> {
    let pretty = ui::use_pretty(force_json);
    match command {
        Command::Pull {
            source,
            name,
            revision,
            package,
            options,
        } => {
            if pretty {
                eprintln!(
                    "{} Pulling {} as {}…",
                    ui::style("1;36", "↓", ui::use_color()),
                    source,
                    name
                );
            }
            let value = client::request(
                data_dir,
                "POST",
                "/pull",
                Some(
                    &json!({"source":source,"name":name,"revision":revision,"package":package,"options":options}),
                ),
            )?;
            if pretty {
                ui::print_show(&value);
                Ok(())
            } else {
                print_json(value)
            }
        }
        Command::Import {
            name,
            path,
            options,
        } => {
            let value = client::request(
                data_dir,
                "POST",
                "/import",
                Some(
                    &json!({"name":name,"path":path.canonicalize().map_err(|e| e.to_string())?,"options":options}),
                ),
            )?;
            if pretty {
                ui::print_show(&value);
                Ok(())
            } else {
                print_json(value)
            }
        }
        Command::Transcribe {
            name,
            input,
            language,
            prompt,
        } => {
            let value = client::transcribe(
                data_dir,
                &name,
                &input,
                language.as_deref(),
                prompt.as_deref(),
            )?;
            if force_json {
                return print_json(value);
            }
            println!(
                "{}",
                value["text"].as_str().ok_or("Missing transcription text")?
            );
            Ok(())
        }
        Command::List => {
            let value = client::request(data_dir, "GET", "/models", None)?;
            if pretty {
                ui::print_model_list(&value);
                Ok(())
            } else {
                print_json(value)
            }
        }
        Command::Ps => {
            let value = client::request(data_dir, "GET", "/ps", None)?;
            if pretty {
                ui::print_ps(&value);
                Ok(())
            } else {
                print_json(value)
            }
        }
        Command::Show { name } => {
            let value = client::show(data_dir, &name)?;
            if pretty {
                ui::print_show(&value);
                Ok(())
            } else {
                print_json(value)
            }
        }
        Command::Load { name, keep_alive } => {
            if pretty {
                eprintln!(
                    "{} Loading {}…",
                    ui::style("1;33", "◐", ui::use_color()),
                    name
                );
            }
            let value = client::request(
                data_dir,
                "POST",
                "/load",
                Some(&json!({"name":name,"keep_alive_s":keep_alive})),
            )?;
            if pretty {
                ui::print_status_action("ready", &value);
                Ok(())
            } else {
                print_json(value)
            }
        }
        Command::Stop { name, force } => {
            let value = client::request(
                data_dir,
                "POST",
                "/stop",
                Some(&json!({"name":name,"force":force})),
            )?;
            if pretty {
                ui::print_status_action("unloaded", &value);
                Ok(())
            } else {
                print_json(value)
            }
        }
        Command::Rm { name } => {
            let value = client::request(data_dir, "POST", "/remove", Some(&json!({"name":name})))?;
            if pretty {
                ui::print_status_action("removed", &value);
                Ok(())
            } else {
                print_json(value)
            }
        }
        Command::Top {
            url,
            interval_ms,
            once,
        } => {
            if force_json {
                let value = client::fetch_ui_state(data_dir, url.as_deref())?;
                return print_json(value);
            }
            top::run(data_dir, url.as_deref(), interval_ms, once)
        }
        Command::Run {
            name,
            prompt,
            url,
            no_thinking,
            params,
        } => run_chat(
            data_dir,
            &name,
            prompt,
            url.as_deref(),
            !no_thinking,
            params,
        ),
        Command::Logs { name, tail } => {
            let value = client::request(
                data_dir,
                "POST",
                "/logs",
                Some(&json!({"name":name,"tail":tail})),
            )?;
            if force_json {
                return print_json(value);
            }
            print!("{}", value["text"].as_str().unwrap_or(""));
            Ok(())
        }
    }
}

fn print_turn_stats(turn: &client::ChatTurn, color: bool) {
    let decode_ms = (turn.total_ms - turn.ttft_ms).max(1.0);
    let tps = if turn.completion_tokens > 0 {
        (turn.completion_tokens as f64 * 1000.0) / decode_ms
    } else {
        0.0
    };
    let hit_pct = if turn.prompt_tokens > 0 {
        (turn.cached_tokens as f64 / turn.prompt_tokens as f64) * 100.0
    } else {
        0.0
    };
    let mut parts = vec![format!("TTFT {:.0}ms", turn.ttft_ms)];
    if tps > 0.0 {
        parts.push(format!("{tps:.1} tok/s"));
    }
    if turn.prompt_tokens > 0 || turn.completion_tokens > 0 {
        parts.push(format!(
            "prompt {} · out {}",
            turn.prompt_tokens, turn.completion_tokens
        ));
    }
    if turn.cached_tokens > 0 {
        parts.push(format!("prefix {} ({hit_pct:.0}%)", turn.cached_tokens));
    }
    if let Some(fr) = &turn.finish_reason {
        parts.push(fr.clone());
    }
    eprintln!(
        "{}",
        ui::style("2", &format!("  [{}]", parts.join(" · ")), color)
    );
}

struct ChatSession<'a> {
    data: &'a Path,
    name: &'a str,
    url: Option<&'a str>,
    tty_out: bool,
    color: bool,
    show_thinking: bool,
    parameters: Map<String, Value>,
    system_prompt: Option<String>,
    messages: Vec<Value>,
    pending_images: Vec<String>,
    total_turns: usize,
    total_prompt: u64,
    total_cached: u64,
    total_completion: u64,
}

impl<'a> ChatSession<'a> {
    fn send(&mut self, prompt_text: String) -> Result<(), String> {
        if self.pending_images.is_empty() {
            self.messages
                .push(json!({"role": "user", "content": prompt_text}));
        } else {
            let mut parts: Vec<Value> = self
                .pending_images
                .drain(..)
                .map(|url| json!({"type": "image_url", "image_url": {"url": url}}))
                .collect();
            if !prompt_text.trim().is_empty() {
                parts.push(json!({"type": "text", "text": prompt_text}));
            }
            self.messages
                .push(json!({"role": "user", "content": parts}));
        }
        let mut wire_messages = Vec::with_capacity(self.messages.len() + 1);
        if let Some(s) = &self.system_prompt {
            wire_messages.push(json!({"role": "system", "content": s}));
        }
        wire_messages.extend(self.messages.iter().cloned());

        let mut body = Value::Object(self.parameters.clone());
        body["model"] = json!(self.name);
        body["messages"] = json!(wire_messages);

        let turn = match client::chat_turn(
            self.data,
            self.url,
            body,
            self.show_thinking && self.tty_out,
            self.color,
        ) {
            Ok(turn) => turn,
            Err(err) => {
                self.messages.pop();
                return Err(err);
            }
        };
        self.total_turns += 1;
        self.total_prompt += turn.prompt_tokens;
        self.total_cached += turn.cached_tokens;
        self.total_completion += turn.completion_tokens;
        if self.tty_out {
            print_turn_stats(&turn, self.color);
        }
        self.messages.push(turn.message);
        Ok(())
    }
}

fn run_chat(
    data: &Path,
    name: &str,
    prompt: Option<String>,
    url: Option<&str>,
    show_thinking: bool,
    parameters: Map<String, Value>,
) -> Result<(), String> {
    use std::io::{IsTerminal, Read, Write};
    if parameters.contains_key("model") || parameters.contains_key("messages") {
        return Err("Use the model argument and prompt for model/messages".into());
    }
    let color = ui::use_color();
    let mut session = ChatSession {
        data,
        name,
        url,
        tty_out: std::io::stdout().is_terminal(),
        color,
        show_thinking,
        parameters,
        system_prompt: None,
        messages: Vec::new(),
        pending_images: Vec::new(),
        total_turns: 0,
        total_prompt: 0,
        total_cached: 0,
        total_completion: 0,
    };

    if let Some(prompt) = prompt {
        return session.send(prompt);
    }
    if !std::io::stdin().is_terminal() {
        let mut text = String::new();
        std::io::stdin()
            .take((32 << 20) + 1)
            .read_to_string(&mut text)
            .map_err(|e| e.to_string())?;
        if text.len() > 32 << 20 {
            return Err("Prompt exceeds 32 MiB".into());
        }
        session.show_thinking = false;
        return session.send(text);
    }

    eprintln!(
        "{} {} {}",
        ui::style("1;36", "◈ Orinfer Chat", color),
        ui::style("1", name, color),
        ui::style(
            "2",
            "· /help for commands (/image, /think, /system, /stats, /clear, /bye)",
            color
        )
    );

    loop {
        let img_badge = if session.pending_images.is_empty() {
            String::new()
        } else {
            format!(" [{} img]", session.pending_images.len())
        };
        print!(
            "{}{} ",
            ui::style("1;36", "❯", color),
            ui::style("33", &img_badge, color)
        );
        std::io::stdout().flush().map_err(|e| e.to_string())?;
        let mut line = String::new();
        if std::io::stdin()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() && session.pending_images.is_empty() {
            continue;
        }
        if matches!(trimmed, "/bye" | "/exit" | "/quit") {
            break;
        }
        if trimmed == "/help" {
            eprintln!(
                "{}",
                ui::style(
                    "2",
                    "Commands:\n  /image <path>           Attach PNG/JPEG/WebP to next message\n  /think on|off|<budget>  Toggle thinking or set thinking_token_budget\n  /system <text>          Set or clear (/system) system prompt\n  /stats                  Show cumulative session token stats\n  /clear                  Clear conversation history\n  /bye                    Exit",
                    color
                )
            );
            continue;
        }
        if trimmed == "/clear" {
            session.messages.clear();
            session.pending_images.clear();
            eprintln!("{}", ui::style("2", "Conversation cleared.", color));
            continue;
        }
        if trimmed == "/stats" {
            let hit = if session.total_prompt > 0 {
                (session.total_cached as f64 / session.total_prompt as f64) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "{}",
                ui::style(
                    "2",
                    &format!(
                        "Turns: {} · Prompt: {} (cached {}, {hit:.1}%) · Output: {}",
                        session.total_turns,
                        session.total_prompt,
                        session.total_cached,
                        session.total_completion
                    ),
                    color
                )
            );
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/image") {
            let path = rest.trim();
            if path.is_empty() {
                eprintln!(
                    "{}",
                    ui::style("33", "Usage: /image <path-to-image>", color)
                );
                continue;
            }
            match client::encode_image_data_url(Path::new(path)) {
                Ok(data_url) => {
                    session.pending_images.push(data_url);
                    eprintln!(
                        "{} Attached {} ({} queued)",
                        ui::style("1;32", "✓", color),
                        path,
                        session.pending_images.len()
                    );
                }
                Err(e) => eprintln!("{} {e}", ui::style("1;31", "×", color)),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/think") {
            let arg = rest.trim();
            match arg {
                "on" => {
                    session.show_thinking = true;
                    session
                        .parameters
                        .insert("enable_thinking".into(), json!(true));
                    session.parameters.remove("thinking_token_budget");
                    eprintln!("{}", ui::style("2", "Thinking enabled.", color));
                }
                "off" => {
                    session.show_thinking = false;
                    session
                        .parameters
                        .insert("enable_thinking".into(), json!(false));
                    session.parameters.remove("thinking_token_budget");
                    eprintln!("{}", ui::style("2", "Thinking disabled.", color));
                }
                num if !num.is_empty() && num.parse::<u64>().is_ok() => {
                    let budget = num.parse::<u64>().unwrap();
                    session.show_thinking = true;
                    session
                        .parameters
                        .insert("enable_thinking".into(), json!(true));
                    session
                        .parameters
                        .insert("thinking_token_budget".into(), json!(budget));
                    eprintln!(
                        "{}",
                        ui::style("2", &format!("Thinking enabled (budget={budget})."), color)
                    );
                }
                _ => eprintln!(
                    "{}",
                    ui::style("33", "Usage: /think on | off | <budget>", color)
                ),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/system") {
            let text = rest.trim();
            if text.is_empty() {
                session.system_prompt = None;
                eprintln!("{}", ui::style("2", "System prompt cleared.", color));
            } else {
                session.system_prompt = Some(text.to_owned());
                eprintln!("{}", ui::style("2", "System prompt updated.", color));
            }
            continue;
        }

        if let Err(err) = session.send(line) {
            eprintln!("{} {err}", ui::style("1;31", "Error:", color));
        }
    }
    Ok(())
}
