use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub const DEFAULT_TOOL_NAMES: &[&str] = &["read", "bash", "edit", "write"];

const PREAMBLE: &str = "You are a coding assistant running inside pi, a coding agent harness. Help users inspect files, run commands, and modify code.";

const CONTEXT_CANDIDATES: &[&str] = &[
    "AGENTS.override.md",
    "AGENTS.md",
    "AGENTS.MD",
    "CLAUDE.md",
    "CLAUDE.MD",
];

#[derive(Debug, Clone)]
pub struct ContextFile {
    pub path: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    pub file_path: String,
    pub base_dir: String,
    pub body: String,
    pub disable_model_invocation: bool,
}

#[derive(Debug, Clone)]
pub struct SystemPromptOptions {
    pub cwd: PathBuf,
    pub selected_tools: Vec<String>,
    pub custom_prompt: Option<String>,
    pub append_system_prompt: Option<String>,
    pub include_docs: bool,
    pub package_dir: Option<PathBuf>,
    pub expose_session_environment: bool,
    pub context_files: Option<Vec<ContextFile>>,
    pub skills: Option<Vec<SkillEntry>>,
}

impl SystemPromptOptions {
    pub fn for_cwd(cwd: PathBuf, selected_tools: Vec<String>) -> Self {
        let package_dir = std::env::var("PI_PACKAGE_DIR").ok().map(PathBuf::from);
        let custom_prompt = discover_custom_system_prompt(&cwd);
        Self {
            cwd,
            selected_tools,
            custom_prompt,
            append_system_prompt: None,
            include_docs: package_dir.is_some(),
            package_dir,
            expose_session_environment: true,
            context_files: None,
            skills: None,
        }
    }
}

pub fn tool_snippet(name: &str) -> Option<&'static str> {
    match name {
        "read" => Some("Read file contents"),
        "bash" => Some("Execute bash commands (ls, grep, find, etc.)"),
        "edit" => Some(
            "Make precise file edits with exact text replacement, including multiple disjoint edits in one call",
        ),
        "write" => Some("Create or overwrite files"),
        "grep" => Some("Search file contents for patterns (respects .gitignore)"),
        "find" => Some("Find files by glob pattern (respects .gitignore)"),
        "ls" => Some("List directory contents"),
        _ => None,
    }
}

fn tool_guidelines(name: &str, expose_session_env: bool) -> Vec<&'static str> {
    match name {
        "read" => vec!["Use read to examine files instead of cat or sed."],
        "bash" => {
            if expose_session_env {
                vec!["You can inspect PI_* environment variables for current model and session details."]
            } else {
                vec![]
            }
        }
        "edit" => vec![
            "Use edit for targeted changes. Batch changes to one file in a single call.",
            "Each edits[].oldText must exactly and uniquely match the original file. Keep matches short and non-overlapping; merge nearby changes without including large unchanged regions.",
        ],
        "write" => vec!["Use write only for new files or complete rewrites."],
        _ => vec![],
    }
}

fn wrap_section(name: &str, content: &str) -> String {
    format!("<{name}>\n{content}\n</{name}>")
}

fn strip_bom(s: &str) -> &str {
    s.strip_prefix('\u{FEFF}').unwrap_or(s)
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

pub fn agent_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("PI_CODING_AGENT_DIR")
        && !d.is_empty() {
            return Some(PathBuf::from(d));
        }
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".pi/agent"))
}

fn find_context_file_in_dir(dir: &Path) -> Option<ContextFile> {
    for &cand in CONTEXT_CANDIDATES {
        let p = dir.join(cand);
        if p.is_file()
            && let Ok(raw) = std::fs::read_to_string(&p) {
                return Some(ContextFile {
                    path: p.to_string_lossy().replace('\\', "/"),
                    content: strip_bom(&raw).to_string(),
                });
            }
    }
    None
}

/// Discover `AGENTS.override.md` / `AGENTS.md` / `CLAUDE.md` matching `pi 1.8.0`:
/// 1. Global agent dir (`~/.pi/agent/` or `$PI_CODING_AGENT_DIR`) first.
/// 2. Ancestors from filesystem root down to `cwd` (root-most -> ... -> cwd).
pub fn load_project_context_files(cwd: &Path) -> Vec<ContextFile> {
    let mut out = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    if let Some(adir) = agent_dir()
        && let Some(cf) = find_context_file_in_dir(&adir) {
            let canon = std::fs::canonicalize(&cf.path).unwrap_or_else(|_| PathBuf::from(&cf.path));
            if seen.insert(canon) {
                out.push(cf);
            }
        }

    let mut ancestors = Vec::new();
    let mut cur = cwd.to_path_buf();
    loop {
        if let Some(cf) = find_context_file_in_dir(&cur) {
            ancestors.push(cf);
        }
        match cur.parent() {
            Some(p) if p != cur => cur = p.to_path_buf(),
            _ => break,
        }
    }
    ancestors.reverse();

    for cf in ancestors {
        let canon = std::fs::canonicalize(&cf.path).unwrap_or_else(|_| PathBuf::from(&cf.path));
        if seen.insert(canon) {
            out.push(cf);
        }
    }

    out
}

pub fn discover_custom_system_prompt(cwd: &Path) -> Option<String> {
    let project_sys = cwd.join(".pi/SYSTEM.md");
    if project_sys.is_file()
        && let Ok(raw) = std::fs::read_to_string(&project_sys)
    {
        let s = strip_bom(&raw);
        if !s.trim().is_empty() {
            return Some(s.to_string());
        }
    }
    if let Some(adir) = agent_dir() {
        let global_sys = adir.join("SYSTEM.md");
        if global_sys.is_file()
            && let Ok(raw) = std::fs::read_to_string(&global_sys)
        {
            let s = strip_bom(&raw);
            if !s.trim().is_empty() {
                return Some(s.to_string());
            }
        }
    }
    None
}

pub fn discover_append_system_prompt(cwd: &Path) -> Option<String> {
    let project_append = cwd.join(".pi/APPEND_SYSTEM.md");
    if project_append.is_file()
        && let Ok(raw) = std::fs::read_to_string(&project_append)
    {
        let s = strip_bom(&raw);
        if !s.trim().is_empty() {
            return Some(s.to_string());
        }
    }
    if let Some(adir) = agent_dir() {
        let global_append = adir.join("APPEND_SYSTEM.md");
        if global_append.is_file()
            && let Ok(raw) = std::fs::read_to_string(&global_append)
        {
            let s = strip_bom(&raw);
            if !s.trim().is_empty() {
                return Some(s.to_string());
            }
        }
    }
    None
}

fn parse_skill_file(path: &Path) -> Option<SkillEntry> {
    let raw = std::fs::read_to_string(path).ok()?;
    let text = strip_bom(&raw);
    let mut name = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("skill")
        .to_string();
    let mut description = String::new();
    let mut disable_model_invocation = false;
    let mut body = text.to_string();

    if let Some(rest) = text.strip_prefix("---\n")
        && let Some(end_idx) = rest.find("\n---") {
            let fm = &rest[..end_idx];
            body = rest[end_idx + 4..].trim_start_matches(['\r', '\n']).to_string();
            for line in fm.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let k = k.trim();
                    let v = v.trim().trim_matches(['"', '\'']);
                    match k {
                        "name" if !v.is_empty() => name = v.to_string(),
                        "description" => description = v.to_string(),
                        "disable-model-invocation" => {
                            disable_model_invocation = v.eq_ignore_ascii_case("true");
                        }
                        _ => {}
                    }
                }
            }
        }
    if description.is_empty() {
        return None;
    }
    Some(SkillEntry {
        name,
        description,
        file_path: path.to_string_lossy().replace('\\', "/"),
        base_dir: path
            .parent()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default(),
        body,
        disable_model_invocation,
    })
}

pub fn load_skills(cwd: &Path) -> Vec<SkillEntry> {
    let mut dirs = Vec::new();
    if let Some(adir) = agent_dir() {
        dirs.push(adir.join("skills"));
    }
    dirs.push(cwd.join(".pi/skills"));

    let mut out = Vec::new();
    let mut seen_names = HashSet::new();
    for root in dirs {
        if !root.is_dir() {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            let skill_path = if p.is_dir() {
                let cand = p.join("SKILL.md");
                if cand.is_file() {
                    Some(cand)
                } else {
                    None
                }
            } else if p.extension().and_then(|s| s.to_str()) == Some("md") {
                Some(p)
            } else {
                None
            };
            if let Some(sp) = skill_path
                && let Some(entry) = parse_skill_file(&sp)
                    && seen_names.insert(entry.name.clone()) {
                        out.push(entry);
                    }
        }
    }
    out
}

pub fn build_system_prompt(opts: &SystemPromptOptions) -> String {
    let mut sections: Vec<String> = Vec::new();

    // 1. preamble (raw text, NOT wrapped in XML)
    let is_custom = opts
        .custom_prompt
        .as_deref()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    if let Some(custom) = &opts.custom_prompt {
        if !custom.trim().is_empty() {
            sections.push(strip_bom(custom).to_string());
        } else {
            sections.push(PREAMBLE.to_string());
        }
    } else {
        sections.push(PREAMBLE.to_string());
    }

    let has_tool = |t: &str| opts.selected_tools.iter().any(|s| s == t);

    if !is_custom {
        // 2. <tools>
        let visible_lines: Vec<String> = opts
            .selected_tools
            .iter()
            .filter_map(|name| tool_snippet(name).map(|snip| format!("- {name}: {snip}")))
            .collect();
        let tools_body = if visible_lines.is_empty() {
            "(none)\n\nAdditional tools may be available.".to_string()
        } else {
            format!(
                "{}\n\nAdditional tools may be available.",
                visible_lines.join("\n")
            )
        };
        sections.push(wrap_section("tools", &tools_body));

        // 3. <rules>
        let mut rules: Vec<String> = Vec::new();
        let mut seen_rules: HashSet<String> = HashSet::new();
        let mut push_rule = |r: &str| {
            let trimmed = r.trim();
            if !trimmed.is_empty() && seen_rules.insert(trimmed.to_string()) {
                rules.push(format!("- {trimmed}"));
            }
        };

        if has_tool("bash") && !has_tool("grep") && !has_tool("find") && !has_tool("ls") {
            push_rule("Use bash for file operations like ls, rg, find");
        }
        for name in &opts.selected_tools {
            for g in tool_guidelines(name, opts.expose_session_environment) {
                push_rule(g);
            }
        }
        push_rule("Be concise in your responses");
        push_rule("Show file paths clearly when working with files");
        sections.push(wrap_section("rules", &rules.join("\n")));

        // 4. <docs> (optional if package_dir configured)
        if opts.include_docs
            && let Some(pkg) = &opts.package_dir {
                let base = pkg.to_string_lossy().replace('\\', "/");
                let readme = format!("{base}/README.md");
                let docs = format!("{base}/docs");
                let examples = format!("{base}/examples");
                let docs_body = format!(
                    "Pi documentation (read only when the user asks about the harness itself, its SDK, extensions, themes, skills, or TUI):\n\
                     - Main documentation: {readme}\n\
                     - Additional docs: {docs}\n\
                     - Examples: {examples} (extensions, custom tools, SDK)\n\
                     - When reading pi docs or examples, resolve docs/... under Additional docs and examples/... under Examples, not the current working directory\n\
                     - When asked about: extensions (docs/extensions.md, examples/extensions/), themes (docs/themes.md), skills (docs/skills.md), prompt templates (docs/prompt-templates.md), TUI components (docs/tui.md), keybindings (docs/keybindings.md), SDK integrations (docs/sdk.md), custom providers (docs/custom-provider.md), adding models (docs/models.md), packages (docs/packages.md), environment variables (docs/environment-variables.md), MCP servers (docs/mcp.md), codemode scripts and non-LLM models such as classifiers and image models (docs/codemode.md)\n\
                     - Before implementing harness changes, read the relevant docs and examples in full, following related cross-references."
                );
                sections.push(wrap_section("docs", &docs_body));
            }
    }

    // 5. <addendum>
    let mut addenda = Vec::new();
    if let Some(discovered) = discover_append_system_prompt(&opts.cwd) {
        addenda.push(discovered);
    }
    if let Some(extra) = &opts.append_system_prompt {
        let s = strip_bom(extra).trim().to_string();
        if !s.is_empty() {
            addenda.push(s);
        }
    }
    if !addenda.is_empty() {
        sections.push(wrap_section("addendum", &addenda.join("\n\n")));
    }

    // 6. <project_context>
    let ctx_files = match &opts.context_files {
        Some(v) => v.clone(),
        None => load_project_context_files(&opts.cwd),
    };
    if !ctx_files.is_empty() {
        let mut parts = vec!["Project-specific instructions and guidelines:".to_string()];
        for cf in &ctx_files {
            parts.push(format!(
                "<project_instructions path=\"{}\">\n{}\n</project_instructions>",
                cf.path, cf.content
            ));
        }
        sections.push(wrap_section("project_context", &parts.join("\n\n")));
    }

    // 7. <skills>
    if has_tool("read") || has_tool("bash") {
        let skills = match &opts.skills {
            Some(v) => v.clone(),
            None => load_skills(&opts.cwd),
        };
        let visible_skills: Vec<&SkillEntry> = skills
            .iter()
            .filter(|s| !s.disable_model_invocation)
            .collect();
        if !visible_skills.is_empty() {
            let read_inst = if has_tool("read") {
                "Use the read tool to load a skill's file when the task matches its description."
            } else {
                "Use bash to load a skill's file when the task matches its description."
            };
            let mut body = format!(
                "The following skills provide specialized instructions for specific tasks.\n\
                 {read_inst}\n\
                 Resolve relative paths against the skill's directory (parent of SKILL.md). Use absolute paths in tool calls.\n\n\
                 <available_skills>\n"
            );
            for sk in visible_skills {
                body.push_str(&format!(
                    "  <skill>\n    <name>{}</name>\n    <description>{}</description>\n    <location>{}</location>\n  </skill>\n",
                    xml_escape(&sk.name),
                    xml_escape(&sk.description),
                    xml_escape(&sk.file_path)
                ));
            }
            body.push_str("</available_skills>");
            sections.push(wrap_section("skills", body.trim()));
        }
    }

    // 8. <cwd>
    let cwd_str = opts.cwd.to_string_lossy().replace('\\', "/");
    sections.push(wrap_section("cwd", &cwd_str));

    sections.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_4_tool_prompt_matches_pi_spec() {
        let opts = SystemPromptOptions {
            cwd: PathBuf::from("/workspace"),
            selected_tools: vec![
                "read".into(),
                "bash".into(),
                "edit".into(),
                "write".into(),
            ],
            custom_prompt: None,
            append_system_prompt: None,
            include_docs: false,
            package_dir: None,
            expose_session_environment: true,
            context_files: Some(vec![ContextFile {
                path: "/workspace/AGENTS.md".into(),
                content: "Rule A".into(),
            }]),
            skills: Some(vec![]),
        };
        let prompt = build_system_prompt(&opts);
        assert!(prompt.starts_with(PREAMBLE));
        assert!(prompt.contains("- Use bash for file operations like ls, rg, find"));
        assert!(prompt.contains("- Use read to examine files instead of cat or sed."));
        assert!(prompt.contains("<project_instructions path=\"/workspace/AGENTS.md\">\nRule A\n</project_instructions>"));
        assert!(prompt.ends_with("<cwd>\n/workspace\n</cwd>"));
    }

    #[test]
    fn rules_omit_bash_file_ops_when_grep_enabled() {
        let opts = SystemPromptOptions {
            cwd: PathBuf::from("/workspace"),
            selected_tools: vec![
                "read".into(),
                "bash".into(),
                "edit".into(),
                "write".into(),
                "grep".into(),
            ],
            custom_prompt: None,
            append_system_prompt: None,
            include_docs: false,
            package_dir: None,
            expose_session_environment: true,
            context_files: Some(vec![]),
            skills: Some(vec![]),
        };
        let prompt = build_system_prompt(&opts);
        assert!(!prompt.contains("Use bash for file operations"));
        assert!(prompt.contains("- grep: Search file contents for patterns (respects .gitignore)"));
    }
}
