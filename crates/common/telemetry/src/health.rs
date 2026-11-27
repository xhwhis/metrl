use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::time::Duration;

use error_stack::{Report, ResultExt};

use crate::TelemetryError;

/// How long a probe waits to connect, and then for each read of the answer.
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// Asks the system port bound at `addr` for `/healthz` and fails unless it
/// answers 200, as a container health check does. An unspecified address,
/// such as the default `0.0.0.0`, is asked on loopback.
pub fn probe(addr: SocketAddr) -> Result<(), Report<TelemetryError>> {
    let ip = match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        ip => ip,
    };
    let addr = SocketAddr::new(ip, addr.port());
    let mut stream = TcpStream::connect_timeout(&addr, PROBE_TIMEOUT)
        .change_context(TelemetryError)
        .attach_with(|| format!("connect to {addr}"))?;
    // HTTP/1.0, so the server closes the connection after its answer.
    let mut response = Vec::new();
    stream
        .set_read_timeout(Some(PROBE_TIMEOUT))
        .and_then(|()| stream.set_write_timeout(Some(PROBE_TIMEOUT)))
        .and_then(|()| stream.write_all(b"GET /healthz HTTP/1.0\r\n\r\n"))
        .and_then(|()| stream.read_to_end(&mut response))
        .change_context(TelemetryError)
        .attach_with(|| format!("GET /healthz from {addr}"))?;
    let response = String::from_utf8_lossy(&response);
    let status = response.lines().next().unwrap_or("");
    // A status line reads `HTTP/1.0 200 OK`.
    if status.split(' ').nth(1) == Some("200") {
        Ok(())
    } else {
        Err(Report::new(TelemetryError)
            .attach(format!("GET /healthz from {addr} answered `{status}`")))
    }
}
