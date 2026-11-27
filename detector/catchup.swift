import AppKit
import Foundation

// The "what did I miss" panel. A window rather than a notification, because
// the answer is a paragraph you read while the meeting carries on, and a
// notification banner takes it away before you have finished.

final class CatchupPanel: NSWindowController {
    private let text = NSTextView()
    private let spinner = NSProgressIndicator()

    init() {
        let panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 460, height: 260),
                            styleMask: [.titled, .closable, .utilityWindow],
                            backing: .buffered, defer: false)
        panel.title = "What did I miss"
        panel.isFloatingPanel = true
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        super.init(window: panel)
        build()
    }

    required init?(coder: NSCoder) { fatalError("not from a nib") }

    private func build() {
        guard let content = window?.contentView else { return }

        let scroll = NSScrollView()
        scroll.translatesAutoresizingMaskIntoConstraints = false
        scroll.hasVerticalScroller = true
        scroll.drawsBackground = false
        text.isEditable = false
        text.drawsBackground = false
        text.textContainerInset = NSSize(width: 18, height: 16)
        scroll.documentView = text
        content.addSubview(scroll)

        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false
        spinner.translatesAutoresizingMaskIntoConstraints = false
        content.addSubview(spinner)

        NSLayoutConstraint.activate([
            scroll.topAnchor.constraint(equalTo: content.topAnchor),
            scroll.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            scroll.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            spinner.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -16),
            spinner.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -14),
        ])
    }

    /// Up on screen straight away with something to look at, because the answer
    /// takes a few seconds and a window that appears later feels broken.
    func waiting(_ message: String) {
        show(markdown: message)
        spinner.startAnimation(nil)
    }

    func answer(_ markdown: String) {
        spinner.stopAnimation(nil)
        show(markdown: markdown)
    }

    private func show(markdown: String) {
        text.textStorage?.setAttributedString(render(markdown))
        text.scroll(.zero)
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }
}

// ── talking to the worker ───────────────────────────────────────────────
// File handoff, the same way capture.pid and marks.jsonl already work: the app
// drops a request in the session folder and the worker leaves its answer there.

func catchupAnswers(_ dir: URL) -> [URL] {
    let files = try? FileManager.default.contentsOfDirectory(at: dir,
                                                             includingPropertiesForKeys: nil)
    return (files ?? []).filter {
        $0.lastPathComponent.hasPrefix("catchup-") && $0.pathExtension == "md"
    }
}

/// The worker touches its heartbeat every quarter second. Without this the app
/// cannot tell a worker that died from one that is still thinking, and it would
/// wait out the whole timeout either way.
func catchupWorkerAlive(_ dir: URL) -> Bool {
    let beat = dir.appendingPathComponent("worker.alive").path
    guard let m = (try? FileManager.default.attributesOfItem(atPath: beat))?[.modificationDate]
            as? Date else { return false }
    return Date().timeIntervalSince(m) < 10
}
