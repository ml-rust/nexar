//! Unit tests for pure-Rust RFC 1035 DNS wire encoding, parsing, and `resolv.conf` parsing.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use super::*;

fn encode_plain_name(name: &str, out: &mut Vec<u8>) {
    for label in name.trim_end_matches('.').split('.') {
        if !label.is_empty() {
            out.push(label.len() as u8);
            out.extend_from_slice(label.as_bytes());
        }
    }
    out.push(0);
}

#[test]
fn encode_srv_query_validates_and_encodes() {
    assert!(encode_srv_query("", 1).is_err());
    assert!(encode_srv_query("a..b", 1).is_err());
    assert!(encode_srv_query("bad!label.local", 1).is_err());
    let long_label = "a".repeat(64);
    assert!(encode_srv_query(&long_label, 1).is_err());

    let pkt = encode_srv_query("_nexar._tcp.example.local.", 0x1234).unwrap();
    assert_eq!(&pkt[0..2], &[0x12, 0x34]);
    assert_eq!(u16::from_be_bytes([pkt[4], pkt[5]]), 1);
    assert_eq!(
        &pkt[pkt.len() - 4..pkt.len() - 2],
        &DNS_TYPE_SRV.to_be_bytes()
    );
    assert_eq!(&pkt[pkt.len() - 2..], &DNS_CLASS_IN.to_be_bytes());
}

#[test]
fn decode_name_rejects_compression_loop() {
    let mut pkt = vec![0u8; 16];
    pkt[12] = 0xC0;
    pkt[13] = 0x0C; // points to itself
    assert!(decode_name(&pkt, 12).is_err());
}

#[test]
fn parse_srv_response_handles_glue_compression_case_and_aaaa() {
    let mut pkt = Vec::new();
    pkt.extend_from_slice(&0xABCDu16.to_be_bytes()); // TXID
    pkt.extend_from_slice(&DNS_FLAG_QR.to_be_bytes()); // QR=1, rcode=0
    pkt.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT=1
    pkt.extend_from_slice(&2u16.to_be_bytes()); // ANCOUNT=2
    pkt.extend_from_slice(&0u16.to_be_bytes()); // NSCOUNT=0
    pkt.extend_from_slice(&2u16.to_be_bytes()); // ARCOUNT=2

    // Question at offset 12 (mixed case to test case-insensitive match)
    encode_plain_name("_NEXAR._tcp.Cluster.Local", &mut pkt);
    pkt.extend_from_slice(&DNS_TYPE_SRV.to_be_bytes());
    pkt.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());

    // Answer 1: compressed owner -> offset 12, target Node1.Cluster.Local
    pkt.extend_from_slice(&[0xC0, 0x0C]);
    pkt.extend_from_slice(&DNS_TYPE_SRV.to_be_bytes());
    pkt.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());
    pkt.extend_from_slice(&60u32.to_be_bytes());
    let mut rdata1 = Vec::new();
    rdata1.extend_from_slice(&10u16.to_be_bytes()); // priority
    rdata1.extend_from_slice(&20u16.to_be_bytes()); // weight
    rdata1.extend_from_slice(&4433u16.to_be_bytes()); // port
    let target_offset = pkt.len() + 2 + 6;
    encode_plain_name("Node1.Cluster.Local", &mut rdata1);
    pkt.extend_from_slice(&(rdata1.len() as u16).to_be_bytes());
    pkt.extend_from_slice(&rdata1);

    // Answer 2: RFC 2782 "." target (must be skipped)
    pkt.extend_from_slice(&[0xC0, 0x0C]);
    pkt.extend_from_slice(&DNS_TYPE_SRV.to_be_bytes());
    pkt.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());
    pkt.extend_from_slice(&60u32.to_be_bytes());
    pkt.extend_from_slice(&7u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&4433u16.to_be_bytes());
    pkt.push(0);

    // Additional 1: A glue via compression pointer
    let ptr = 0xC000u16 | (target_offset as u16);
    pkt.extend_from_slice(&ptr.to_be_bytes());
    pkt.extend_from_slice(&DNS_TYPE_A.to_be_bytes());
    pkt.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());
    pkt.extend_from_slice(&60u32.to_be_bytes());
    pkt.extend_from_slice(&4u16.to_be_bytes());
    pkt.extend_from_slice(&[10, 0, 0, 5]);

    // Additional 2: AAAA glue with lowercase name
    encode_plain_name("node1.cluster.local", &mut pkt);
    pkt.extend_from_slice(&DNS_TYPE_AAAA.to_be_bytes());
    pkt.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());
    pkt.extend_from_slice(&60u32.to_be_bytes());
    pkt.extend_from_slice(&16u16.to_be_bytes());
    pkt.extend_from_slice(&Ipv6Addr::LOCALHOST.octets());

    let (records, truncated) = parse_srv_response(
        &pkt,
        0xABCD,
        "_nexar._tcp.cluster.local",
        Some("svc.cluster.local"),
        "test",
    )
    .unwrap();
    assert!(!truncated);
    assert_eq!(records.len(), 2);
    assert_eq!(
        records[0].target,
        DialTarget::Socket {
            addr: "10.0.0.5:4433".parse().unwrap(),
            server_name: "svc.cluster.local".into(),
        }
    );
    assert_eq!(
        records[1].target,
        DialTarget::Socket {
            addr: "[::1]:4433".parse().unwrap(),
            server_name: "svc.cluster.local".into(),
        }
    );
}

#[test]
fn parse_srv_response_rejects_short_malformed_rdata_and_question_mismatch() {
    let mut pkt = Vec::new();
    pkt.extend_from_slice(&0x0042u16.to_be_bytes()); // TXID
    pkt.extend_from_slice(&DNS_FLAG_QR.to_be_bytes());
    pkt.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT=1
    pkt.extend_from_slice(&1u16.to_be_bytes()); // ANCOUNT=1
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    encode_plain_name("_nexar._tcp.local", &mut pkt);
    pkt.extend_from_slice(&DNS_TYPE_SRV.to_be_bytes());
    pkt.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());

    // Wrong expected question name
    assert!(parse_srv_response(&pkt, 0x0042, "_other._tcp.local", None, "test").is_err());

    // Answer with rdlen = 7 whose label claims length 5 (extends past rdata_end)
    pkt.extend_from_slice(&[0xC0, 0x0C]);
    pkt.extend_from_slice(&DNS_TYPE_SRV.to_be_bytes());
    pkt.extend_from_slice(&DNS_CLASS_IN.to_be_bytes());
    pkt.extend_from_slice(&60u32.to_be_bytes());
    pkt.extend_from_slice(&7u16.to_be_bytes());
    pkt.extend_from_slice(&1u16.to_be_bytes()); // priority
    pkt.extend_from_slice(&1u16.to_be_bytes()); // weight
    pkt.extend_from_slice(&4433u16.to_be_bytes()); // port
    pkt.push(5); // truncated label spilling outside rdata_end
    pkt.extend_from_slice(b"abcde\0"); // trailing bytes belonging to next RR

    assert!(parse_srv_response(&pkt, 0x0042, "_nexar._tcp.local", None, "test").is_err());
}

#[test]
fn parse_resolv_conf_extracts_ipv4_ipv6_and_numeric_scope() {
    let text = "\
# comment
nameserver 127.0.0.1 # inline comment
nameserver ::1
nameserver fe80::1%2
nameserver fe80::1%eth0
search example.local
nameserver not-an-ip
";
    let addrs = parse_resolv_conf(text);
    assert_eq!(
        addrs,
        vec![
            "127.0.0.1:53".parse::<SocketAddr>().unwrap(),
            "[::1]:53".parse::<SocketAddr>().unwrap(),
            SocketAddr::V6(SocketAddrV6::new(
                "fe80::1".parse::<Ipv6Addr>().unwrap(),
                53,
                0,
                2
            )),
        ]
    );
}
