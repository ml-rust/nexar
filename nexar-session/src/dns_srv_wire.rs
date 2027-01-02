//! Pure-Rust RFC 1035 DNS wire encoding, decompression, SRV/glue parsing, and `resolv.conf` parsing.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV6};

use nexar_core::{DialTarget, NexarError, Result};

use crate::resolver::SrvRecord;

/// DNS record type for IPv4 address (`A`).
pub(crate) const DNS_TYPE_A: u16 = 1;
/// DNS record type for IPv6 address (`AAAA`).
pub(crate) const DNS_TYPE_AAAA: u16 = 28;
/// DNS record type for service locator (`SRV`, RFC 2782).
pub(crate) const DNS_TYPE_SRV: u16 = 33;
/// DNS class `IN` (Internet).
pub(crate) const DNS_CLASS_IN: u16 = 1;

/// DNS header length in bytes.
pub(crate) const DNS_HEADER_LEN: usize = 12;
/// Header flag bit indicating a response (`QR`).
pub(crate) const DNS_FLAG_QR: u16 = 0x8000;
/// Header flag bit indicating truncation (`TC`).
pub(crate) const DNS_FLAG_TC: u16 = 0x0200;
/// Header flag bit requesting recursion (`RD`).
pub(crate) const DNS_FLAG_RD: u16 = 0x0100;
/// Header mask for the 4-bit response code (`RCODE`).
pub(crate) const DNS_RCODE_MASK: u16 = 0x000F;

/// Maximum compression pointer jumps allowed while decoding one domain name.
pub(crate) const MAX_COMPRESSION_JUMPS: usize = 16;
/// Maximum decoded dotted domain name length in bytes.
pub(crate) const MAX_DNS_NAME_LEN: usize = 253;

/// Parsed DNS header fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DnsHeader {
    pub(crate) txid: u16,
    pub(crate) flags: u16,
    pub(crate) qdcount: u16,
    pub(crate) ancount: u16,
    pub(crate) nscount: u16,
    pub(crate) arcount: u16,
}

impl DnsHeader {
    pub(crate) fn is_response(self) -> bool {
        (self.flags & DNS_FLAG_QR) != 0
    }

    pub(crate) fn is_truncated(self) -> bool {
        (self.flags & DNS_FLAG_TC) != 0
    }

    pub(crate) fn rcode(self) -> u16 {
        self.flags & DNS_RCODE_MASK
    }
}

/// Validates `name` per RFC 1035/2782 rules and encodes a single-question `SRV`/`IN` query.
pub(crate) fn encode_srv_query(name: &str, txid: u16) -> Result<Vec<u8>> {
    let trimmed = normalize_query_name(name)?;
    let mut buf = Vec::with_capacity(DNS_HEADER_LEN + trimmed.len() + 6);
    buf.extend_from_slice(&txid.to_be_bytes());
    buf.extend_from_slice(&DNS_FLAG_RD.to_be_bytes());
    buf.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT
    buf.extend_from_slice(&0u16.to_be_bytes()); // ANCOUNT
    buf.extend_from_slice(&0u16.to_be_bytes()); // NSCOUNT
    buf.extend_from_slice(&0u16.to_be_bytes()); // ARCOUNT

    for label in trimmed.split('.') {
        buf.push(label.len() as u8);
        buf.extend_from_slice(label.as_bytes());
    }
    buf.push(0); // Root label terminator
    buf.extend_from_slice(&DNS_TYPE_SRV.to_be_bytes());
    buf.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());
    Ok(buf)
}

pub(crate) fn normalize_query_name(name: &str) -> Result<&str> {
    let trimmed = name.strip_suffix('.').unwrap_or(name);
    if trimmed.is_empty() || trimmed.len() > MAX_DNS_NAME_LEN {
        return Err(NexarError::InvalidConfig(format!(
            "DNS SRV name length {} out of valid range 1..={MAX_DNS_NAME_LEN}",
            trimmed.len()
        )));
    }
    for label in trimmed.split('.') {
        if label.is_empty() || label.len() > 63 {
            return Err(NexarError::InvalidConfig(format!(
                "invalid DNS label length {} in '{name}'",
                label.len()
            )));
        }
        if !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(NexarError::InvalidConfig(format!(
                "DNS label '{label}' in '{name}' contains disallowed characters"
            )));
        }
    }
    Ok(trimmed)
}

/// Parses the 12-byte RFC 1035 header.
pub(crate) fn parse_header(packet: &[u8]) -> Result<DnsHeader> {
    if packet.len() < DNS_HEADER_LEN {
        return Err(NexarError::DecodeFailed(
            "DNS packet shorter than 12-byte header".into(),
        ));
    }
    Ok(DnsHeader {
        txid: read_u16_be(packet, 0)?,
        flags: read_u16_be(packet, 2)?,
        qdcount: read_u16_be(packet, 4)?,
        ancount: read_u16_be(packet, 6)?,
        nscount: read_u16_be(packet, 8)?,
        arcount: read_u16_be(packet, 10)?,
    })
}

/// Decodes a possibly compressed RFC 1035 domain name starting at `start`.
///
/// Returns `(decoded_lowercase_name, offset_immediately_after_name_in_stream)`.
pub(crate) fn decode_name(packet: &[u8], start: usize) -> Result<(String, usize)> {
    let mut labels: Vec<String> = Vec::new();
    let mut total_len = 0usize;
    let mut pos = start;
    let mut end_offset = None;
    let mut jumps = 0usize;

    loop {
        let len_byte = *packet
            .get(pos)
            .ok_or_else(|| NexarError::DecodeFailed("DNS name truncated".into()))?;

        if len_byte == 0 {
            let next = pos.saturating_add(1);
            let final_offset = end_offset.unwrap_or(next);
            return Ok((labels.join("."), final_offset));
        }

        let tag = len_byte & 0xC0;
        if tag == 0xC0 {
            jumps = jumps.saturating_add(1);
            if jumps > MAX_COMPRESSION_JUMPS {
                return Err(NexarError::DecodeFailed(
                    "DNS compression pointer jump limit exceeded".into(),
                ));
            }
            let low_byte = *packet.get(pos.saturating_add(1)).ok_or_else(|| {
                NexarError::DecodeFailed("DNS compression pointer truncated".into())
            })?;
            let target = ((usize::from(len_byte & 0x3F)) << 8) | usize::from(low_byte);
            if target >= packet.len() {
                return Err(NexarError::DecodeFailed(
                    "DNS compression pointer out of bounds".into(),
                ));
            }
            if end_offset.is_none() {
                end_offset = Some(pos.saturating_add(2));
            }
            pos = target;
            continue;
        }

        if tag != 0 {
            return Err(NexarError::DecodeFailed(format!(
                "unsupported DNS label tag byte 0x{len_byte:02x}"
            )));
        }

        let label_len = usize::from(len_byte);
        if label_len > 63 {
            return Err(NexarError::DecodeFailed(
                "DNS label exceeds 63 bytes".into(),
            ));
        }
        let label_start = pos.saturating_add(1);
        let label_end = label_start.saturating_add(label_len);
        let label_bytes = packet
            .get(label_start..label_end)
            .ok_or_else(|| NexarError::DecodeFailed("DNS label extends past packet end".into()))?;
        let label_str = std::str::from_utf8(label_bytes)
            .map_err(|_| NexarError::DecodeFailed("DNS label contains invalid UTF-8".into()))?;

        let added = if labels.is_empty() {
            label_len
        } else {
            label_len.saturating_add(1)
        };
        total_len = total_len.saturating_add(added);
        if total_len > MAX_DNS_NAME_LEN {
            return Err(NexarError::DecodeFailed(format!(
                "decoded DNS name exceeds {MAX_DNS_NAME_LEN} bytes"
            )));
        }
        labels.push(label_str.to_ascii_lowercase());
        pos = label_end;
    }
}

/// Parses a DNS response packet into SRV records enriched with `ADDITIONAL` glue IPs.
///
/// Validates TXID, `QR`, single echoed question (`QNAME`/`QTYPE`/`QCLASS`), and strict
/// per-RR `rdata` bounds on SRV targets. Returns `(records, truncated)`.
pub(crate) fn parse_srv_response(
    packet: &[u8],
    expected_txid: u16,
    expected_name: &str,
    tls_server_name: Option<&str>,
    target_label: &str,
) -> Result<(Vec<SrvRecord>, bool)> {
    let header = parse_header(packet)?;
    if header.txid != expected_txid {
        return Err(NexarError::DecodeFailed(format!(
            "DNS response txid mismatch: expected 0x{expected_txid:04x}, got 0x{:04x}",
            header.txid
        )));
    }
    if !header.is_response() {
        return Err(NexarError::DecodeFailed(
            "DNS packet is missing QR response bit".into(),
        ));
    }
    if header.is_truncated() {
        return Ok((Vec::new(), true));
    }
    if header.rcode() != 0 {
        return Err(NexarError::ConnectionFailed {
            target: target_label.into(),
            message: format!("DNS SRV query returned rcode {}", header.rcode()),
        });
    }
    if header.qdcount != 1 {
        return Err(NexarError::DecodeFailed(format!(
            "DNS SRV response must echo exactly 1 question, got {}",
            header.qdcount
        )));
    }

    let expected_lower = expected_name
        .strip_suffix('.')
        .unwrap_or(expected_name)
        .to_ascii_lowercase();
    let (qname, next) = decode_name(packet, DNS_HEADER_LEN)?;
    let qtype = read_u16_be(packet, next)?;
    let qclass = read_u16_be(packet, next.saturating_add(2))?;
    if qname != expected_lower || qtype != DNS_TYPE_SRV || qclass != DNS_CLASS_IN {
        return Err(NexarError::DecodeFailed(format!(
            "DNS response question mismatch: got ({qname}, type={qtype}, class={qclass})"
        )));
    }
    let mut offset = next.saturating_add(4);

    let mut raw_srv: Vec<(u16, u16, u16, String)> = Vec::new();
    for _ in 0..header.ancount {
        let (_, next) = decode_name(packet, offset)?;
        let (rtype, rclass, rdlen, rdata_start) = parse_rr_header(packet, next)?;
        let rdata_end = rdata_start.saturating_add(rdlen);
        if rdata_end > packet.len() {
            return Err(NexarError::DecodeFailed(
                "DNS answer rdata extends past packet end".into(),
            ));
        }
        if rtype == DNS_TYPE_SRV && rclass == DNS_CLASS_IN {
            if rdlen < 7 {
                return Err(NexarError::DecodeFailed(
                    "DNS SRV answer rdata shorter than 7 bytes".into(),
                ));
            }
            let priority = read_u16_be(packet, rdata_start)?;
            let weight = read_u16_be(packet, rdata_start.saturating_add(2))?;
            let port = read_u16_be(packet, rdata_start.saturating_add(4))?;
            let bounded = packet
                .get(..rdata_end)
                .ok_or_else(|| NexarError::DecodeFailed("DNS SRV rdata out of bounds".into()))?;
            let (host, target_end) = decode_name(bounded, rdata_start.saturating_add(6))?;
            if target_end > rdata_end {
                return Err(NexarError::DecodeFailed(
                    "DNS SRV target extends past rdata boundary".into(),
                ));
            }
            // RFC 2782: target "." means service is decidedly not available.
            if !host.is_empty() && port > 0 {
                raw_srv.push((priority, weight, port, host));
            }
        }
        offset = rdata_end;
    }

    for _ in 0..header.nscount {
        let (_, next) = decode_name(packet, offset)?;
        let (_, _, rdlen, rdata_start) = parse_rr_header(packet, next)?;
        offset = rdata_start.saturating_add(rdlen);
        if offset > packet.len() {
            return Err(NexarError::DecodeFailed(
                "DNS authority rdata extends past packet end".into(),
            ));
        }
    }

    let mut glue: HashMap<String, Vec<IpAddr>> = HashMap::new();
    for _ in 0..header.arcount {
        let (name, next) = decode_name(packet, offset)?;
        let (rtype, rclass, rdlen, rdata_start) = parse_rr_header(packet, next)?;
        let rdata_end = rdata_start.saturating_add(rdlen);
        if rdata_end > packet.len() {
            return Err(NexarError::DecodeFailed(
                "DNS additional rdata extends past packet end".into(),
            ));
        }
        if rclass == DNS_CLASS_IN {
            if rtype == DNS_TYPE_A
                && rdlen == 4
                && let Some(bytes) = packet.get(rdata_start..rdata_end)
                && let Ok(octets) = <[u8; 4]>::try_from(bytes)
            {
                glue.entry(name)
                    .or_default()
                    .push(IpAddr::V4(Ipv4Addr::from(octets)));
            } else if rtype == DNS_TYPE_AAAA
                && rdlen == 16
                && let Some(bytes) = packet.get(rdata_start..rdata_end)
                && let Ok(octets) = <[u8; 16]>::try_from(bytes)
            {
                glue.entry(name)
                    .or_default()
                    .push(IpAddr::V6(Ipv6Addr::from(octets)));
            }
        }
        offset = rdata_end;
    }

    let mut records = Vec::new();
    for (priority, weight, port, host) in raw_srv {
        if let Some(ips) = glue.get(&host) {
            let server_name = tls_server_name.unwrap_or(&host).to_string();
            for ip in ips {
                records.push(SrvRecord {
                    priority,
                    weight,
                    target: DialTarget::Socket {
                        addr: SocketAddr::new(*ip, port),
                        server_name: server_name.clone(),
                    },
                });
            }
        } else {
            records.push(SrvRecord {
                priority,
                weight,
                target: DialTarget::Host { host, port },
            });
        }
    }

    Ok((records, false))
}

/// Parses `nameserver` directives from `/etc/resolv.conf` contents.
pub(crate) fn parse_resolv_conf(contents: &str) -> Vec<SocketAddr> {
    let mut servers = Vec::new();
    for line in contents.lines() {
        let trimmed = line.split(['#', ';']).next().unwrap_or("").trim();
        let mut parts = trimmed.split_whitespace();
        if parts.next() != Some("nameserver") {
            continue;
        }
        let Some(raw_addr) = parts.next() else {
            continue;
        };
        if let Some((ip_str, scope_str)) = raw_addr.split_once('%') {
            if let (Ok(v6), Ok(scope_id)) = (ip_str.parse::<Ipv6Addr>(), scope_str.parse::<u32>()) {
                servers.push(SocketAddr::V6(SocketAddrV6::new(v6, 53, 0, scope_id)));
            } else {
                tracing::debug!(
                    nameserver = raw_addr,
                    "skipping scoped nameserver without numeric scope id"
                );
            }
        } else if let Ok(ip) = raw_addr.parse::<IpAddr>() {
            servers.push(SocketAddr::new(ip, 53));
        } else if let Ok(sock) = raw_addr.parse::<SocketAddr>() {
            servers.push(sock);
        }
    }
    servers
}

fn parse_rr_header(packet: &[u8], offset: usize) -> Result<(u16, u16, usize, usize)> {
    let end = offset.saturating_add(10);
    if end > packet.len() {
        return Err(NexarError::DecodeFailed(
            "DNS resource header truncated".into(),
        ));
    }
    let rtype = read_u16_be(packet, offset)?;
    let rclass = read_u16_be(packet, offset.saturating_add(2))?;
    let rdlen = usize::from(read_u16_be(packet, offset.saturating_add(8))?);
    Ok((rtype, rclass, rdlen, end))
}

fn read_u16_be(packet: &[u8], offset: usize) -> Result<u16> {
    let slice = packet
        .get(offset..offset.saturating_add(2))
        .ok_or_else(|| NexarError::DecodeFailed("DNS u16 field truncated".into()))?;
    let bytes: [u8; 2] = slice
        .try_into()
        .map_err(|_| NexarError::DecodeFailed("DNS u16 field length mismatch".into()))?;
    Ok(u16::from_be_bytes(bytes))
}

#[cfg(test)]
#[path = "dns_srv_wire_tests.rs"]
mod tests;
