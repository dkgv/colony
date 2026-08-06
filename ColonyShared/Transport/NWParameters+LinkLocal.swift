import Network

extension NWParameters {
    // Activation/control TCP parameters tuned for low-latency small-message exchange.
    // The pipeline sends one tiny hidden-state tensor per decode token; Nagle's
    // algorithm would coalesce + wait for ACKs and add 40–200 ms per round-trip.
    // We disable Nagle on every TCP connection in the cluster.
    nonisolated static var lowLatencyTCP: NWParameters {
        let params = NWParameters.tcp
        if let tcpOptions = params.defaultProtocolStack.transportProtocol as? NWProtocolTCP.Options {
            tcpOptions.noDelay = true
            tcpOptions.enableKeepalive = true
            tcpOptions.keepaliveIdle = 30
        }
        return params
    }

    // When connecting to a link-local address (169.254.x.x), prohibit WiFi and
    // cellular so the OS is forced to route via the USB Ethernet interface.
    // Without this, macOS may pick the WiFi source IP for a link-local
    // destination, causing asymmetric routing that iOS rejects.
    nonisolated static func tcp(to host: String) -> NWParameters {
        let params = lowLatencyTCP
        if host.hasPrefix("169.254.") {
            params.prohibitedInterfaceTypes = [.wifi, .cellular]
        }
        return params
    }
}
