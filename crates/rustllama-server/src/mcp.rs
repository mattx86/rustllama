//! MCP (Model Context Protocol) client: JSON-RPC 2.0 over Streamable HTTP or a
//! stdio child process. Used by the `/v1/responses` `mcp` tool
//! ([`crate::responses`]): `tools/list` to offer a server's tools to the model,
//! `tools/call` to run the calls it makes.
//!
//! Servers come from `[[mcp_servers]]` ([`rustllama_config::McpServerConfig`]); a
//! request may name an HTTP server by `server_url` only where
//! `[server].mcp_request_urls` allows it (it has this server open connections to any
//! URL a client sends). A stdio server is never started from a request.
//!
//! Streamable HTTP: every message is a POST with `Accept: application/json,
//! text/event-stream`; the reply is a JSON body or an SSE stream carrying the
//! response (server-to-client requests on it are not served). The `Mcp-Session-Id`
//! the server hands out on `initialize` rides on every later request, with
//! `MCP-Protocol-Version`. A 404 on a session means it expired: the client is
//! dropped and the next use connects again. Stdio: one JSON message a line; a
//! server's `ping` is answered, its other requests get "method not found".

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;

/// The protocol version offered on `initialize` (the server may answer an older one).
const PROTOCOL_VERSION: &str = "2025-06-18";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const LIST_TIMEOUT: Duration = Duration::from_secs(60);
const CALL_TIMEOUT: Duration = Duration::from_secs(300);

/// Where an MCP server lives and how it may be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpServerSpec {
    pub label: String,
    pub url: Option<String>,
    pub headers: Vec<(String, String)>,
    pub command: Option<String>,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    /// Empty = every tool the server lists.
    pub allowed_tools: Vec<String>,
    /// Calls run without asking the client.
    pub never_approve: bool,
    /// Per-tool exceptions (the object form of a request's `require_approval`): tools
    /// that run without asking / that always ask, whatever `never_approve` says.
    pub approve_never: Vec<String>,
    pub approve_always: Vec<String>,
}

impl McpServerSpec {
    pub fn from_config(c: &rustllama_config::McpServerConfig) -> Self {
        Self {
            label: c.label.clone(),
            url: (!c.url.is_empty()).then(|| c.url.clone()),
            headers: c
                .headers
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            command: (!c.command.is_empty()).then(|| c.command.clone()),
            args: c.args.clone(),
            env: c.env.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            allowed_tools: c.allowed_tools.clone(),
            never_approve: c.require_approval == "never",
            approve_never: Vec::new(),
            approve_always: Vec::new(),
        }
    }

    /// Whether a call of `tool` waits for the client's `mcp_approval_response`.
    pub fn needs_approval(&self, tool: &str) -> bool {
        if self.approve_always.iter().any(|t| t == tool) {
            return true;
        }
        if self.approve_never.iter().any(|t| t == tool) {
            return false;
        }
        !self.never_approve
    }

    /// The key a connection is cached under: the transport, not the request-level
    /// tool filter / approval policy.
    fn connection_key(&self) -> String {
        match (&self.url, &self.command) {
            (Some(u), _) => {
                let mut h: Vec<String> = self
                    .headers
                    .iter()
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect();
                h.sort();
                format!("{}|url:{u}|{}", self.label, h.join("&"))
            }
            (None, Some(c)) => format!("{}|cmd:{c} {}", self.label, self.args.join(" ")),
            (None, None) => self.label.clone(),
        }
    }
}

/// One tool a server lists.
#[derive(Debug, Clone, PartialEq)]
pub struct McpTool {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: Value,
    pub annotations: Value,
}

/// A `tools/call` result as text for the model.
#[derive(Debug, Clone, PartialEq)]
pub struct McpCallOutput {
    pub text: String,
    /// The server flagged the call as failed (`isError`).
    pub is_error: bool,
}

#[derive(Debug)]
pub enum McpError {
    /// The transport failed (process gone, connection refused, session expired): the
    /// cached client is no longer usable.
    Transport(String),
    /// The server answered with a JSON-RPC error (or an unusable result).
    Rpc(String),
}

impl std::fmt::Display for McpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            McpError::Transport(m) | McpError::Rpc(m) => f.write_str(m),
        }
    }
}

enum Transport {
    Http {
        client: reqwest::Client,
        url: String,
        headers: Vec<(String, String)>,
        session: std::sync::Mutex<Option<String>>,
    },
    Stdio(Mutex<StdioProc>),
}

struct StdioProc {
    _child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    stdout: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
}

/// A connected (initialized) MCP server.
pub struct McpClient {
    label: String,
    transport: Transport,
    next_id: AtomicU64,
    protocol: std::sync::Mutex<String>,
}

impl McpClient {
    /// Start / reach the server and run the `initialize` handshake.
    pub async fn connect(spec: &McpServerSpec) -> Result<Self, McpError> {
        let transport = match (&spec.url, &spec.command) {
            (Some(url), _) => Transport::Http {
                client: reqwest::Client::builder()
                    .connect_timeout(CONNECT_TIMEOUT)
                    .build()
                    .map_err(|e| McpError::Transport(format!("http client: {e}")))?,
                url: url.clone(),
                headers: spec.headers.clone(),
                session: std::sync::Mutex::new(None),
            },
            (None, Some(cmd)) => {
                Transport::Stdio(Mutex::new(spawn_stdio(cmd, &spec.args, &spec.env)?))
            }
            (None, None) => return Err(McpError::Transport("no url or command".into())),
        };
        let client = Self {
            label: spec.label.clone(),
            transport,
            next_id: AtomicU64::new(1),
            protocol: std::sync::Mutex::new(PROTOCOL_VERSION.to_string()),
        };
        let init = tokio::time::timeout(
            CONNECT_TIMEOUT,
            client.request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "rustllama", "version": env!("CARGO_PKG_VERSION")},
                }),
            ),
        )
        .await
        .map_err(|_| McpError::Transport(format!("mcp {}: initialize timed out", spec.label)))??;
        if let Some(v) = init.get("protocolVersion").and_then(Value::as_str) {
            *client.protocol.lock().expect("protocol") = v.to_string();
        }
        client
            .notify("notifications/initialized", json!({}))
            .await?;
        Ok(client)
    }

    /// Every tool the server lists (following `nextCursor`).
    pub async fn list_tools(&self) -> Result<Vec<McpTool>, McpError> {
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..64 {
            let params = match &cursor {
                Some(c) => json!({"cursor": c}),
                None => json!({}),
            };
            let r = tokio::time::timeout(LIST_TIMEOUT, self.request("tools/list", params))
                .await
                .map_err(|_| {
                    McpError::Transport(format!("mcp {}: tools/list timed out", self.label))
                })??;
            for t in r
                .get("tools")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let Some(name) = t.get("name").and_then(Value::as_str) else {
                    continue;
                };
                tools.push(McpTool {
                    name: name.to_string(),
                    description: t
                        .get("description")
                        .and_then(Value::as_str)
                        .map(String::from),
                    input_schema: t
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                    annotations: t.get("annotations").cloned().unwrap_or(Value::Null),
                });
            }
            cursor = r
                .get("nextCursor")
                .and_then(Value::as_str)
                .map(String::from);
            if cursor.is_none() {
                break;
            }
        }
        Ok(tools)
    }

    /// Run one tool. `arguments` is the model's JSON object.
    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<McpCallOutput, McpError> {
        let r = tokio::time::timeout(
            CALL_TIMEOUT,
            self.request("tools/call", json!({"name": name, "arguments": arguments})),
        )
        .await
        .map_err(|_| {
            McpError::Transport(format!("mcp {}: tools/call {name} timed out", self.label))
        })??;
        Ok(call_output(&r))
    }

    fn next_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value, McpError> {
        let id = self.next_id();
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let reply = match &self.transport {
            Transport::Http { .. } => self.http_send(&msg, Some(id)).await?,
            Transport::Stdio(p) => Some(stdio_request(&mut *p.lock().await, &msg, id).await?),
        };
        let reply = reply.ok_or_else(|| McpError::Rpc(format!("{method}: no response")))?;
        if let Some(e) = reply.get("error") {
            let m = e.get("message").and_then(Value::as_str).unwrap_or("error");
            return Err(McpError::Rpc(format!("{method}: {m}")));
        }
        reply
            .get("result")
            .cloned()
            .ok_or_else(|| McpError::Rpc(format!("{method}: response has no result")))
    }

    async fn notify(&self, method: &str, params: Value) -> Result<(), McpError> {
        let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
        match &self.transport {
            Transport::Http { .. } => {
                self.http_send(&msg, None).await?;
            }
            Transport::Stdio(p) => {
                let mut p = p.lock().await;
                write_line(&mut p.stdin, &msg).await?;
            }
        }
        Ok(())
    }

    /// POST one message; for a request, the response with `id`.
    async fn http_send(&self, msg: &Value, id: Option<u64>) -> Result<Option<Value>, McpError> {
        let Transport::Http {
            client,
            url,
            headers,
            session,
        } = &self.transport
        else {
            unreachable!("http_send on a stdio transport");
        };
        let mut rb = client
            .post(url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .body(msg.to_string());
        for (k, v) in headers {
            rb = rb.header(k.as_str(), v.as_str());
        }
        let sid = session.lock().expect("session").clone();
        if let Some(sid) = sid.as_deref() {
            rb = rb.header("Mcp-Session-Id", sid);
            let proto = self.protocol.lock().expect("protocol").clone();
            rb = rb.header("MCP-Protocol-Version", proto);
        }
        let resp = rb
            .send()
            .await
            .map_err(|e| McpError::Transport(format!("mcp {}: {e}", self.label)))?;
        if let Some(s) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
        {
            *session.lock().expect("session") = Some(s.to_string());
        }
        let status = resp.status();
        if status == reqwest::StatusCode::NOT_FOUND && sid.is_some() {
            return Err(McpError::Transport(format!(
                "mcp {}: session expired",
                self.label
            )));
        }
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            let body: String = body.chars().take(300).collect();
            return Err(McpError::Transport(format!(
                "mcp {}: HTTP {status}: {body}",
                self.label
            )));
        }
        let Some(id) = id else {
            return Ok(None);
        };
        let is_sse = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|c| c.starts_with("text/event-stream"));
        if !is_sse {
            let v: Value = resp
                .json()
                .await
                .map_err(|e| McpError::Transport(format!("mcp {}: bad JSON: {e}", self.label)))?;
            return Ok(find_response(&v, id));
        }
        let mut stream = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk =
                chunk.map_err(|e| McpError::Transport(format!("mcp {}: {e}", self.label)))?;
            buf.extend_from_slice(&chunk);
            for data in drain_sse(&mut buf) {
                if let Ok(v) = serde_json::from_str::<Value>(&data) {
                    if let Some(r) = find_response(&v, id) {
                        return Ok(Some(r));
                    }
                }
            }
        }
        Err(McpError::Transport(format!(
            "mcp {}: stream ended without a response",
            self.label
        )))
    }
}

/// The JSON-RPC response with `id` in a message or batch.
fn find_response(v: &Value, id: u64) -> Option<Value> {
    let is_it = |m: &Value| {
        m.get("id").and_then(Value::as_u64) == Some(id)
            && (m.get("result").is_some() || m.get("error").is_some())
    };
    match v {
        Value::Array(a) => a.iter().find(|m| is_it(m)).cloned(),
        m if is_it(m) => Some(m.clone()),
        _ => None,
    }
}

/// Complete SSE events' `data:` payloads, removed from `buf`.
fn drain_sse(buf: &mut Vec<u8>) -> Vec<String> {
    let mut out = Vec::new();
    loop {
        // An event ends at a blank line (LF or CRLF).
        let end = buf
            .windows(2)
            .position(|w| w == b"\n\n")
            .map(|p| (p, 2))
            .into_iter()
            .chain(
                buf.windows(4)
                    .position(|w| w == b"\r\n\r\n")
                    .map(|p| (p, 4)),
            )
            .min_by_key(|&(p, _)| p);
        let Some((end, sep)) = end else {
            return out;
        };
        let block: Vec<u8> = buf.drain(..end + sep).collect();
        let block = String::from_utf8_lossy(&block[..end]);
        let data: Vec<&str> = block
            .lines()
            .filter_map(|l| l.strip_prefix("data:"))
            .map(|l| l.strip_prefix(' ').unwrap_or(l))
            .collect();
        if !data.is_empty() {
            out.push(data.join("\n"));
        }
    }
}

/// A `tools/call` result as text: the text parts, other parts named, structured
/// content as JSON where there is no text.
fn call_output(r: &Value) -> McpCallOutput {
    let mut parts: Vec<String> = Vec::new();
    for c in r
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match c.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = c.get("text").and_then(Value::as_str) {
                    parts.push(t.to_string());
                }
            }
            Some("resource") => {
                let res = c.get("resource").unwrap_or(&Value::Null);
                match res.get("text").and_then(Value::as_str) {
                    Some(t) => parts.push(t.to_string()),
                    None => parts.push(format!(
                        "[resource: {}]",
                        res.get("uri").and_then(Value::as_str).unwrap_or("?")
                    )),
                }
            }
            Some("resource_link") => parts.push(format!(
                "[resource: {}]",
                c.get("uri").and_then(Value::as_str).unwrap_or("?")
            )),
            Some(kind @ ("image" | "audio")) => parts.push(format!(
                "[{kind}: {}]",
                c.get("mimeType").and_then(Value::as_str).unwrap_or("?")
            )),
            _ => {}
        }
    }
    if parts.is_empty() {
        if let Some(s) = r.get("structuredContent") {
            parts.push(s.to_string());
        }
    }
    McpCallOutput {
        text: parts.join("\n"),
        is_error: r.get("isError").and_then(Value::as_bool).unwrap_or(false),
    }
}

fn spawn_stdio(
    cmd: &str,
    args: &[String],
    env: &[(String, String)],
) -> Result<StdioProc, McpError> {
    let build = |program: &str, pre: &[&str]| {
        let mut c = tokio::process::Command::new(program);
        c.args(pre)
            .args(args)
            .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        c
    };
    let spawned = build(cmd, &[]).spawn();
    // Windows: `npx` / `uvx` are .cmd scripts CreateProcess does not resolve.
    #[cfg(windows)]
    let spawned = match spawned {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => build("cmd", &["/C", cmd]).spawn(),
        other => other,
    };
    let mut child = spawned.map_err(|e| McpError::Transport(format!("start `{cmd}`: {e}")))?;
    let stdin = child.stdin.take().expect("piped stdin");
    let stdout = child.stdout.take().expect("piped stdout");
    if let Some(stderr) = child.stderr.take() {
        // The server's own log, at debug level.
        let name = cmd.to_string();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(l)) = lines.next_line().await {
                tracing::debug!(server = %name, "mcp stderr: {l}");
            }
        });
    }
    Ok(StdioProc {
        _child: child,
        stdin,
        stdout: BufReader::new(stdout).lines(),
    })
}

async fn write_line(stdin: &mut tokio::process::ChildStdin, msg: &Value) -> Result<(), McpError> {
    let mut line = msg.to_string();
    line.push('\n');
    stdin
        .write_all(line.as_bytes())
        .await
        .map_err(|e| McpError::Transport(format!("mcp stdio write: {e}")))?;
    stdin
        .flush()
        .await
        .map_err(|e| McpError::Transport(format!("mcp stdio write: {e}")))
}

async fn stdio_request(p: &mut StdioProc, msg: &Value, id: u64) -> Result<Value, McpError> {
    write_line(&mut p.stdin, msg).await?;
    loop {
        let line = p
            .stdout
            .next_line()
            .await
            .map_err(|e| McpError::Transport(format!("mcp stdio read: {e}")))?
            .ok_or_else(|| McpError::Transport("mcp server exited".into()))?;
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
            continue; // stray log output on stdout
        };
        if let Some(r) = find_response(&v, id) {
            return Ok(r);
        }
        // A request from the server: answer ping, refuse the rest.
        if let (Some(rid), Some(method)) = (v.get("id"), v.get("method").and_then(Value::as_str)) {
            let reply = if method == "ping" {
                json!({"jsonrpc": "2.0", "id": rid, "result": {}})
            } else {
                json!({"jsonrpc": "2.0", "id": rid,
                       "error": {"code": -32601, "message": format!("method not found: {method}")}})
            };
            write_line(&mut p.stdin, &reply).await?;
        }
    }
}

/// The servers `[[mcp_servers]]` defines plus live connections, shared by requests.
#[derive(Default)]
pub struct McpRegistry {
    configured: HashMap<String, McpServerSpec>,
    allow_request_urls: bool,
    clients: Mutex<HashMap<String, Arc<McpClient>>>,
}

impl McpRegistry {
    pub fn new(servers: &[rustllama_config::McpServerConfig], allow_request_urls: bool) -> Self {
        Self {
            configured: servers
                .iter()
                .filter(|s| s.enabled)
                .map(|s| (s.label.clone(), McpServerSpec::from_config(s)))
                .collect(),
            allow_request_urls,
            clients: Mutex::new(HashMap::new()),
        }
    }

    /// The server a request's `mcp` tool names: a configured one by `server_label`
    /// (the request may narrow its tools / set its approval policy), else — where
    /// allowed — the request's own `server_url`.
    pub fn resolve(&self, tool: &Value) -> Result<McpServerSpec, String> {
        let label = tool
            .get("server_label")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or("an mcp tool needs a server_label")?;
        let mut spec = match self.configured.get(label) {
            Some(s) => s.clone(),
            None => {
                let Some(url) = tool.get("server_url").and_then(Value::as_str) else {
                    return Err(format!(
                        "no MCP server \"{label}\" is configured ([[mcp_servers]])"
                    ));
                };
                if !self.allow_request_urls {
                    return Err(format!(
                        "MCP server \"{label}\" is not configured, and request server_url is \
                         disabled ([server].mcp_request_urls)"
                    ));
                }
                if !(url.starts_with("http://") || url.starts_with("https://")) {
                    return Err("server_url must be an http(s) URL".into());
                }
                McpServerSpec {
                    label: label.to_string(),
                    url: Some(url.to_string()),
                    headers: Vec::new(),
                    command: None,
                    args: Vec::new(),
                    env: Vec::new(),
                    allowed_tools: Vec::new(),
                    never_approve: false,
                    approve_never: Vec::new(),
                    approve_always: Vec::new(),
                }
            }
        };
        if spec.url.is_some() {
            if let Some(h) = tool.get("headers").and_then(Value::as_object) {
                for (k, v) in h {
                    if let Some(v) = v.as_str() {
                        spec.headers.retain(|(hk, _)| !hk.eq_ignore_ascii_case(k));
                        spec.headers.push((k.clone(), v.to_string()));
                    }
                }
            }
        }
        if let Some(allowed) = allowed_tool_names(tool.get("allowed_tools")) {
            spec.allowed_tools = if spec.allowed_tools.is_empty() {
                allowed
            } else {
                allowed
                    .into_iter()
                    .filter(|n| spec.allowed_tools.contains(n))
                    .collect()
            };
        }
        match tool.get("require_approval") {
            Some(Value::String(s)) if s == "never" => spec.never_approve = true,
            Some(Value::String(s)) if s == "always" => spec.never_approve = false,
            // `{"never": {"tool_names": [...]}, "always": {"tool_names": [...]}}`: a tool
            // named in neither asks (the API's default).
            Some(Value::Object(o)) => {
                spec.never_approve = false;
                spec.approve_never = allowed_tool_names(o.get("never")).unwrap_or_default();
                spec.approve_always = allowed_tool_names(o.get("always")).unwrap_or_default();
            }
            _ => {}
        }
        Ok(spec)
    }

    /// The live client for `spec`, connecting on first use.
    pub async fn client(&self, spec: &McpServerSpec) -> Result<Arc<McpClient>, McpError> {
        let key = spec.connection_key();
        if let Some(c) = self.clients.lock().await.get(&key) {
            return Ok(c.clone());
        }
        let c = Arc::new(McpClient::connect(spec).await?);
        self.clients.lock().await.insert(key, c.clone());
        Ok(c)
    }

    /// Forget a client whose transport failed; the next use reconnects.
    pub async fn drop_client(&self, spec: &McpServerSpec) {
        self.clients.lock().await.remove(&spec.connection_key());
    }

    /// `tools/list` filtered by the spec's allowed tools, reconnecting once on a
    /// transport failure.
    pub async fn list_tools(&self, spec: &McpServerSpec) -> Result<Vec<McpTool>, String> {
        let mut tools = match self.client(spec).await {
            Ok(c) => match c.list_tools().await {
                Ok(t) => t,
                Err(McpError::Transport(_)) => {
                    self.drop_client(spec).await;
                    self.client(spec)
                        .await
                        .map_err(|e| e.to_string())?
                        .list_tools()
                        .await
                        .map_err(|e| e.to_string())?
                }
                Err(e) => return Err(e.to_string()),
            },
            Err(e) => return Err(e.to_string()),
        };
        if !spec.allowed_tools.is_empty() {
            tools.retain(|t| spec.allowed_tools.contains(&t.name));
        }
        Ok(tools)
    }

    /// `tools/call`, reconnecting once on a transport failure.
    pub async fn call_tool(
        &self,
        spec: &McpServerSpec,
        name: &str,
        args: Value,
    ) -> Result<McpCallOutput, String> {
        let first = match self.client(spec).await {
            Ok(c) => c.call_tool(name, args.clone()).await,
            Err(e) => Err(e),
        };
        match first {
            Ok(o) => Ok(o),
            Err(McpError::Transport(_)) => {
                self.drop_client(spec).await;
                let c = self.client(spec).await.map_err(|e| e.to_string())?;
                c.call_tool(name, args).await.map_err(|e| e.to_string())
            }
            Err(e) => Err(e.to_string()),
        }
    }
}

/// `allowed_tools`: a list of names, or `{"tool_names": [...]}`.
fn allowed_tool_names(v: Option<&Value>) -> Option<Vec<String>> {
    let list = match v? {
        Value::Array(a) => a,
        Value::Object(o) => o.get("tool_names")?.as_array()?,
        _ => return None,
    };
    Some(
        list.iter()
            .filter_map(Value::as_str)
            .map(String::from)
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_and_batch_responses_are_found() {
        let mut buf = b"event: message\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n\n\
                        data: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"ok\":1}}\r\n\r\ndata: {\"par"
            .to_vec();
        let events = drain_sse(&mut buf);
        assert_eq!(events.len(), 2);
        assert!(find_response(&serde_json::from_str(&events[0]).unwrap(), 7).is_none());
        let r = find_response(&serde_json::from_str(&events[1]).unwrap(), 7).unwrap();
        assert_eq!(r["result"]["ok"], 1);
        assert_eq!(buf, b"data: {\"par");
        let batch = json!([{"jsonrpc": "2.0", "id": 1, "result": {}}, {"jsonrpc": "2.0", "id": 2, "error": {"message": "x"}}]);
        assert!(find_response(&batch, 2).unwrap().get("error").is_some());
        assert!(find_response(&batch, 3).is_none());
    }

    #[test]
    fn call_output_flattens_content() {
        let r = json!({"content": [
            {"type": "text", "text": "a"},
            {"type": "image", "mimeType": "image/png", "data": "..."},
            {"type": "resource", "resource": {"uri": "file:///x", "text": "body"}}
        ], "isError": true});
        let o = call_output(&r);
        assert_eq!(o.text, "a\n[image: image/png]\nbody");
        assert!(o.is_error);
        let o = call_output(&json!({"content": [], "structuredContent": {"t": 3}}));
        assert_eq!(o.text, "{\"t\":3}");
    }

    #[test]
    fn resolve_uses_config_then_gated_request_urls() {
        let cfg = rustllama_config::McpServerConfig {
            label: "docs".into(),
            command: "srv".into(),
            allowed_tools: vec!["read".into(), "list".into()],
            ..Default::default()
        };
        let reg = McpRegistry::new(std::slice::from_ref(&cfg), false);
        let s = reg
            .resolve(
                &json!({"type": "mcp", "server_label": "docs", "allowed_tools": ["read", "write"],
                             "require_approval": "never", "server_url": "http://ignored"}),
            )
            .unwrap();
        assert_eq!(s.command.as_deref(), Some("srv"));
        assert!(
            s.url.is_none(),
            "a configured server keeps its own transport"
        );
        assert_eq!(
            s.allowed_tools,
            vec!["read".to_string()],
            "a request narrows, never widens"
        );
        assert!(s.never_approve);
        assert!(
            !reg.resolve(&json!({"server_label": "docs"}))
                .unwrap()
                .never_approve
        );
        let s = reg
            .resolve(&json!({"server_label": "docs",
                             "require_approval": {"never": {"tool_names": ["read"]}}}))
            .unwrap();
        assert!(!s.needs_approval("read"));
        assert!(s.needs_approval("list"), "unnamed tools ask");
        assert!(reg
            .resolve(&json!({"server_label": "web", "server_url": "https://x/mcp"}))
            .is_err());
        let open = McpRegistry::new(&[], true);
        let s = open
            .resolve(
                &json!({"server_label": "web", "server_url": "https://x/mcp",
                             "headers": {"Authorization": "Bearer t"},
                             "allowed_tools": {"tool_names": ["q"]}}),
            )
            .unwrap();
        assert_eq!(s.url.as_deref(), Some("https://x/mcp"));
        assert_eq!(
            s.headers,
            vec![("Authorization".to_string(), "Bearer t".to_string())]
        );
        assert_eq!(s.allowed_tools, vec!["q".to_string()]);
        assert!(open
            .resolve(&json!({"server_label": "f", "server_url": "file:///etc"}))
            .is_err());
        assert!(open.resolve(&json!({"server_label": "x"})).is_err());
    }
}
