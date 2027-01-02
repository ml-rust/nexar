//! HTTP `CONNECT` forward-proxy client with optional Basic/Bearer authentication.

use std::fmt;
use std::net::{Ipv6Addr, SocketAddr};
use std::str::FromStr;
use std::time::Duration;

use bytes::Bytes;
use http::uri::Authority;
use nexar_core::{NexarError, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::h2::handshake::{deadline_from, duration_ms, remaining};
use crate::h2::io::PrefixedIo;

/// Maximum permitted HTTP response header size from a `CONNECT` proxy.
pub const MAX_PROXY_RESPONSE_BYTES: usize = 8192;

/// Default timeout for establishing an HTTP `CONNECT` tunnel through a proxy.
pub const DEFAULT_PROXY_TIMEOUT: Duration = Duration::from_secs(10);

const BASE64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Authentication credentials for an HTTP `CONNECT` forward proxy.
#[derive(Clone, PartialEq, Eq)]
pub enum ProxyAuth {
    /// HTTP Basic authentication (`Proxy-Authorization: Basic <base64(user:pass)>`).
    Basic {
        /// Proxy username (must not contain `:` or ASCII control characters `< 0x20` or `0x7f`).
        username: String,
        /// Proxy password (must not contain ASCII control characters `< 0x20` or `0x7f`).
        password: String,
    },
    /// HTTP Bearer token authentication (`Proxy-Authorization: Bearer <token>`).
    Bearer(String),
}

impl fmt::Debug for ProxyAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Basic { .. } => f
                .debug_struct("Basic")
                .field("username", &"[REDACTED]")
                .field("password", &"[REDACTED]")
                .finish(),
            Self::Bearer(_) => f.debug_tuple("Bearer").field(&"[REDACTED]").finish(),
        }
    }
}

/// Configuration for tunneling outbound HTTP/2 connections through an HTTP `CONNECT` proxy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpProxyConfig {
    proxy_addr: SocketAddr,
    auth: Option<ProxyAuth>,
    timeout: Duration,
}

impl HttpProxyConfig {
    /// Creates an unauthenticated [`HttpProxyConfig`] pointing at `proxy_addr`.
    #[must_use]
    pub const fn new(proxy_addr: SocketAddr) -> Self {
        Self {
            proxy_addr,
            auth: None,
            timeout: DEFAULT_PROXY_TIMEOUT,
        }
    }

    /// Configures proxy authentication credentials.
    #[must_use]
    pub fn with_auth(mut self, auth: ProxyAuth) -> Self {
        self.auth = Some(auth);
        self
    }

    /// Sets the timeout for TCP connect, `CONNECT` request write, and response header read.
    ///
    /// Durations shorter than 1 ms are clamped to 1 ms.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.max(Duration::from_millis(1));
        self
    }

    /// Returns the socket address of the HTTP forward proxy.
    #[must_use]
    pub const fn proxy_addr(&self) -> SocketAddr {
        self.proxy_addr
    }

    /// Returns the configured proxy authentication credentials, if any.
    #[must_use]
    pub const fn auth(&self) -> Option<&ProxyAuth> {
        self.auth.as_ref()
    }

    /// Returns the configured proxy handshake timeout.
    #[must_use]
    pub const fn timeout(&self) -> Duration {
        self.timeout
    }
}

/// Opens a TCP tunnel to `authority` (`host:port`) via the HTTP `CONNECT` proxy in `proxy`.
///
/// Any trailing bytes read past the `\r\n\r\n` header terminator are preserved in [`PrefixedIo`]
/// so the subsequent TLS handshake receives them intact.
///
/// # Errors
///
/// Returns [`NexarError::InvalidConfig`] on unsafe control characters or invalid credentials,
/// [`NexarError::Timeout`] if the proxy stalls past `proxy.timeout()`,
/// [`NexarError::AuthFailed`] on HTTP `407`, or [`NexarError::Transport`] on malformed,
/// oversized, or other non-`200` proxy responses.
pub async fn connect_via_proxy(
    proxy: &HttpProxyConfig,
    authority: &str,
) -> Result<PrefixedIo<TcpStream>> {
    validate_authority(authority)?;
    let request = build_connect_request(authority, proxy.auth.as_ref())?;
    let timeout_ms = duration_ms(proxy.timeout);
    let deadline = deadline_from(proxy.timeout);

    let mut tcp = tokio::time::timeout(
        remaining(deadline, "http_proxy_connect", timeout_ms)?,
        TcpStream::connect(proxy.proxy_addr),
    )
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "http_proxy_connect",
        timeout_ms,
    })?
    .map_err(|err| NexarError::ConnectionFailed {
        target: proxy.proxy_addr.to_string(),
        message: err.to_string(),
    })?;
    tcp.set_nodelay(true)?;

    tokio::time::timeout(
        remaining(deadline, "http_proxy_write", timeout_ms)?,
        tcp.write_all(request.as_bytes()),
    )
    .await
    .map_err(|_| NexarError::Timeout {
        stage: "http_proxy_write",
        timeout_ms,
    })?
    .map_err(|err| NexarError::transport_with_source("failed writing HTTP CONNECT request", err))?;

    let mut buf = Vec::with_capacity(512);
    let mut tmp = [0u8; 1024];
    let mut scan_from = 0usize;
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf, scan_from) {
            break pos;
        }
        if buf.len() >= MAX_PROXY_RESPONSE_BYTES {
            return Err(NexarError::transport(format!(
                "HTTP proxy response exceeded {MAX_PROXY_RESPONSE_BYTES} bytes without terminator"
            )));
        }
        let max_read = (MAX_PROXY_RESPONSE_BYTES - buf.len()).min(tmp.len());
        let Some(read_slice) = tmp.get_mut(..max_read) else {
            return Err(NexarError::transport(
                "HTTP proxy response buffer sizing error",
            ));
        };
        let n = tokio::time::timeout(
            remaining(deadline, "http_proxy_read", timeout_ms)?,
            tcp.read(read_slice),
        )
        .await
        .map_err(|_| NexarError::Timeout {
            stage: "http_proxy_read",
            timeout_ms,
        })?
        .map_err(|err| {
            NexarError::transport_with_source("failed reading HTTP CONNECT response", err)
        })?;
        if n == 0 {
            return Err(NexarError::transport(
                "HTTP proxy closed connection before completing CONNECT response",
            ));
        }
        scan_from = buf.len().saturating_sub(3);
        if let Some(received) = read_slice.get(..n) {
            buf.extend_from_slice(received);
        }
    };

    let head = buf.get(..header_end).unwrap_or(&[]);
    let status = parse_status_line(head)?;
    match status {
        200 => {
            let tail_start = header_end.saturating_add(4);
            let trailing = buf.get(tail_start..).unwrap_or(&[]);
            Ok(PrefixedIo::new(Bytes::copy_from_slice(trailing), tcp))
        }
        407 => Err(NexarError::AuthFailed(
            "HTTP proxy rejected credentials with 407 Proxy Authentication Required".into(),
        )),
        code => Err(NexarError::transport(format!(
            "HTTP proxy rejected CONNECT to {authority} with status {code}"
        ))),
    }
}

fn validate_no_ctl(field: &str, value: &str) -> Result<()> {
    if value.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(NexarError::InvalidConfig(format!(
            "{field} must not contain control characters"
        )));
    }
    Ok(())
}

fn validate_authority(authority: &str) -> Result<()> {
    if authority.is_empty() {
        return Err(NexarError::InvalidConfig(
            "HTTP CONNECT authority must not be empty".into(),
        ));
    }
    if authority
        .bytes()
        .any(|b| !b.is_ascii() || b <= 0x20 || b == 0x7f)
    {
        return Err(NexarError::InvalidConfig(
            "HTTP CONNECT authority must contain only printable non-space ASCII".into(),
        ));
    }
    if authority.contains('@') {
        return Err(NexarError::InvalidConfig(
            "HTTP CONNECT authority must not contain userinfo '@'".into(),
        ));
    }
    let parsed = Authority::from_str(authority).map_err(|err| {
        NexarError::InvalidConfig(format!(
            "invalid HTTP CONNECT authority '{authority}': {err}"
        ))
    })?;
    let host = parsed.host();
    if host.is_empty() {
        return Err(NexarError::InvalidConfig(
            "HTTP CONNECT authority host must not be empty".into(),
        ));
    }
    if host.starts_with('[') || host.ends_with(']') {
        let Some(inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
            return Err(NexarError::InvalidConfig(format!(
                "HTTP CONNECT authority has unmatched brackets: '{authority}'"
            )));
        };
        if Ipv6Addr::from_str(inner).is_err() {
            return Err(NexarError::InvalidConfig(format!(
                "HTTP CONNECT authority has invalid IPv6 literal: '{authority}'"
            )));
        }
    }
    match parsed.port_u16() {
        Some(port) if port > 0 => Ok(()),
        _ => Err(NexarError::InvalidConfig(format!(
            "HTTP CONNECT authority requires a non-zero numeric port: '{authority}'"
        ))),
    }
}

fn build_connect_request(authority: &str, auth: Option<&ProxyAuth>) -> Result<String> {
    validate_authority(authority)?;
    let mut req = format!("CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n");
    if let Some(auth) = auth {
        match auth {
            ProxyAuth::Basic { username, password } => {
                validate_no_ctl("proxy username", username)?;
                validate_no_ctl("proxy password", password)?;
                if username.contains(':') {
                    return Err(NexarError::InvalidConfig(
                        "proxy Basic username must not contain ':'".into(),
                    ));
                }
                let mut raw = Vec::with_capacity(username.len() + 1 + password.len());
                raw.extend_from_slice(username.as_bytes());
                raw.push(b':');
                raw.extend_from_slice(password.as_bytes());
                let encoded = encode_base64(&raw);
                req.push_str("Proxy-Authorization: Basic ");
                req.push_str(&encoded);
                req.push_str("\r\n");
            }
            ProxyAuth::Bearer(token) => {
                if token.is_empty() {
                    return Err(NexarError::InvalidConfig(
                        "proxy bearer token must not be empty".into(),
                    ));
                }
                if token.bytes().any(|b| b <= 0x20 || b >= 0x7f) {
                    return Err(NexarError::InvalidConfig(
                        "proxy bearer token must contain only visible ASCII characters".into(),
                    ));
                }
                req.push_str("Proxy-Authorization: Bearer ");
                req.push_str(token);
                req.push_str("\r\n");
            }
        }
    }
    req.push_str("\r\n");
    Ok(req)
}

fn find_header_end(buf: &[u8], scan_from: usize) -> Option<usize> {
    let slice = buf.get(scan_from..)?;
    slice
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|pos| scan_from.saturating_add(pos))
}

fn parse_status_line(head: &[u8]) -> Result<u16> {
    let line_end = head
        .windows(2)
        .position(|w| w == b"\r\n")
        .unwrap_or(head.len());
    let line = head.get(..line_end).unwrap_or(&[]);
    let line_str = std::str::from_utf8(line)
        .map_err(|_| NexarError::transport("HTTP proxy status line is not valid UTF-8"))?;

    let rest = line_str
        .strip_prefix("HTTP/1.1 ")
        .or_else(|| line_str.strip_prefix("HTTP/1.0 "))
        .ok_or_else(|| {
            NexarError::transport(format!("malformed HTTP proxy status line: '{line_str}'"))
        })?;

    let code_str = rest
        .get(..3)
        .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
        .ok_or_else(|| {
            NexarError::transport(format!("invalid HTTP proxy status code in: '{line_str}'"))
        })?;

    if let Some(after) = rest.as_bytes().get(3)
        && *after != b' '
    {
        return Err(NexarError::transport(format!(
            "malformed HTTP proxy status line: '{line_str}'"
        )));
    }

    code_str
        .parse::<u16>()
        .map_err(|_| NexarError::transport(format!("invalid HTTP proxy status code: '{code_str}'")))
}

fn encode_base64(input: &[u8]) -> String {
    let out_len = input.len().div_ceil(3).saturating_mul(4);
    let mut out = String::with_capacity(out_len);
    let (chunks, remainder) = input.as_chunks::<3>();
    for &[a, b, c] in chunks {
        let n = (u32::from(a) << 16) | (u32::from(b) << 8) | u32::from(c);
        push_b64(&mut out, (n >> 18) & 0x3f);
        push_b64(&mut out, (n >> 12) & 0x3f);
        push_b64(&mut out, (n >> 6) & 0x3f);
        push_b64(&mut out, n & 0x3f);
    }
    match *remainder {
        [a] => {
            let n = u32::from(a) << 16;
            push_b64(&mut out, (n >> 18) & 0x3f);
            push_b64(&mut out, (n >> 12) & 0x3f);
            out.push_str("==");
        }
        [a, b] => {
            let n = (u32::from(a) << 16) | (u32::from(b) << 8);
            push_b64(&mut out, (n >> 18) & 0x3f);
            push_b64(&mut out, (n >> 12) & 0x3f);
            push_b64(&mut out, (n >> 6) & 0x3f);
            out.push('=');
        }
        _ => {}
    }
    out
}

fn push_b64(out: &mut String, idx: u32) {
    if let Some(&byte) = BASE64_TABLE.get(idx as usize) {
        out.push(byte as char);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn base64_rfc4648_vectors() {
        let cases = [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ];
        for (input, expected) in cases {
            assert_eq!(encode_base64(input.as_bytes()), expected);
        }
    }

    #[test]
    fn rejects_crlf_nul_and_colon_injection() {
        assert!(build_connect_request("host:443\r\nEvil: 1", None).is_err());
        assert!(build_connect_request("host:443\nEvil: 1", None).is_err());
        assert!(build_connect_request("host:443\0", None).is_err());
        assert!(build_connect_request("host 443", None).is_err());
        assert!(build_connect_request("", None).is_err());

        let bad_user_colon = ProxyAuth::Basic {
            username: "user:extra".into(),
            password: "pw".into(),
        };
        assert!(build_connect_request("host:443", Some(&bad_user_colon)).is_err());

        let bad_user_crlf = ProxyAuth::Basic {
            username: "user\r\n".into(),
            password: "pw".into(),
        };
        assert!(build_connect_request("host:443", Some(&bad_user_crlf)).is_err());

        let bad_pass_crlf = ProxyAuth::Basic {
            username: "user".into(),
            password: "pw\r\n".into(),
        };
        assert!(build_connect_request("host:443", Some(&bad_pass_crlf)).is_err());

        let bad_bearer = ProxyAuth::Bearer("tok\r\nInjected: 1".into());
        assert!(build_connect_request("host:443", Some(&bad_bearer)).is_err());
    }

    #[test]
    fn parses_status_lines() {
        assert_eq!(
            parse_status_line(b"HTTP/1.1 200 OK\r\nFoo: bar").unwrap(),
            200
        );
        assert_eq!(
            parse_status_line(b"HTTP/1.0 200 Connection established").unwrap(),
            200
        );
        assert_eq!(
            parse_status_line(b"HTTP/1.1 407 Proxy Authentication Required").unwrap(),
            407
        );
        assert_eq!(parse_status_line(b"HTTP/1.1 502 Bad Gateway").unwrap(), 502);
        assert!(parse_status_line(b"HTTP/2 200 OK").is_err());
        assert!(parse_status_line(b"HTTP/1.1 2000 OK").is_err());
        assert!(parse_status_line(b"GARBAGE").is_err());
        assert!(parse_status_line(b"HTTP/1.1 abc OK").is_err());
    }

    #[test]
    fn proxy_auth_debug_redacts_secrets() {
        let basic = ProxyAuth::Basic {
            username: "alice".into(),
            password: "super-secret-password".into(),
        };
        let rendered_basic = format!("{basic:?}");
        assert!(!rendered_basic.contains("alice"));
        assert!(!rendered_basic.contains("super-secret-password"));
        assert!(rendered_basic.contains("[REDACTED]"));

        let bearer = ProxyAuth::Bearer("eyJhbGciOiJIUzI1NiJ9.secret".into());
        let rendered_bearer = format!("{bearer:?}");
        assert!(!rendered_bearer.contains("secret"));
        assert!(rendered_bearer.contains("[REDACTED]"));
    }
}
