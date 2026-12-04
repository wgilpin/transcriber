import AVFoundation
import CoreAudio
import Foundation

// Two-track capture: your mic on one file, the meeting app's output on another.
// Separate tracks mean "me" is free — diarization only has to split the far end.

let sysObj = AudioObjectID(kAudioObjectSystemObject)

func paddr(_ sel: AudioObjectPropertySelector,
           _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(mSelector: sel, mScope: scope, mElement: kAudioObjectPropertyElementMain)
}

func processObjects() -> [AudioObjectID] {
    var a = paddr(kAudioHardwarePropertyProcessObjectList)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(sysObj, &a, 0, nil, &size) == noErr, size > 0 else { return [] }
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
    guard AudioObjectGetPropertyData(sysObj, &a, 0, nil, &size, &ids) == noErr else { return [] }
    return ids
}

func stringProp(_ o: AudioObjectID, _ sel: AudioObjectPropertySelector) -> String? {
    var a = paddr(sel)
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    var out: Unmanaged<CFString>?
    let st = withUnsafeMutablePointer(to: &out) { AudioObjectGetPropertyData(o, &a, 0, nil, &size, $0) }
    guard st == noErr, let v = out?.takeRetainedValue() else { return nil }
    return v as String
}

func u32Prop(_ o: AudioObjectID, _ sel: AudioObjectPropertySelector) -> UInt32? {
    var a = paddr(sel)
    var size = UInt32(MemoryLayout<UInt32>.size)
    var v: UInt32 = 0
    guard AudioObjectGetPropertyData(o, &a, 0, nil, &size, &v) == noErr else { return nil }
    return v
}

/// Devices that actually have input channels, with their names and transport.
func inputDevices() -> [(id: AudioObjectID, name: String, transport: UInt32)] {
    var a = paddr(kAudioHardwarePropertyDevices)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(sysObj, &a, 0, nil, &size) == noErr, size > 0 else { return [] }
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
    guard AudioObjectGetPropertyData(sysObj, &a, 0, nil, &size, &ids) == noErr else { return [] }

    var out: [(AudioObjectID, String, UInt32)] = []
    for d in ids {
        var ca = paddr(kAudioDevicePropertyStreamConfiguration, kAudioObjectPropertyScopeInput)
        var csz: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(d, &ca, 0, nil, &csz) == noErr, csz > 0 else { continue }
        let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(csz), alignment: 16)
        defer { raw.deallocate() }
        guard AudioObjectGetPropertyData(d, &ca, 0, nil, &csz, raw) == noErr else { continue }
        let abl = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
        let channels = abl.reduce(0) { $0 + Int($1.mNumberChannels) }
        guard channels > 0 else { continue }
        let name = stringProp(d, kAudioObjectPropertyName) ?? "device \(d)"
        let transport = u32Prop(d, kAudioDevicePropertyTransportType) ?? kAudioDeviceTransportTypeUnknown
        out.append((d, name, transport))
    }
    return out
}

/// The input device macOS itself is set to - the one the meeting app opens when
/// you speak. Following it is the whole point: "external" is a guess, and a
/// dock or monitor that exposes a USB input nobody speaks into wins that guess.
func defaultInputDevice() -> AudioObjectID? {
    var a = paddr(kAudioHardwarePropertyDefaultInputDevice)
    var dev = AudioObjectID(kAudioObjectUnknown)
    var sz = UInt32(MemoryLayout<AudioObjectID>.size)
    guard AudioObjectGetPropertyData(sysObj, &a, 0, nil, &sz, &dev) == noErr,
          dev != kAudioObjectUnknown else { return nil }
    return dev
}

func defaultOutputUID() -> String? {
    for sel in [kAudioHardwarePropertyDefaultSystemOutputDevice,
                kAudioHardwarePropertyDefaultOutputDevice] {
        var a = paddr(sel)
        var dev = AudioObjectID(kAudioObjectUnknown)
        var sz = UInt32(MemoryLayout<AudioObjectID>.size)
        if AudioObjectGetPropertyData(sysObj, &a, 0, nil, &sz, &dev) == noErr,
           dev != kAudioObjectUnknown, let uid = stringProp(dev, kAudioDevicePropertyDeviceUID) {
            return uid
        }
    }
    return nil
}

// ── args ────────────────────────────────────────────────────────────────
let args = CommandLine.arguments
func argValue(_ k: String) -> String? {
    guard let i = args.firstIndex(of: k), i + 1 < args.count else { return nil }
    return args[i + 1]
}
if let path = argValue("--out") {
    FileManager.default.createFile(atPath: path, contents: nil)
    freopen(path, "w", stdout); freopen(path, "a", stderr)
}
setvbuf(stdout, nil, _IOLBF, 0)

/// Built-in, or a virtual device something else installed - neither is a mic
/// you chose to speak into, and the built-in one is silent with the lid shut.
func isExternal(_ transport: UInt32) -> Bool {
    ![kAudioDeviceTransportTypeBuiltIn,
      kAudioDeviceTransportTypeVirtual,
      kAudioDeviceTransportTypeAggregate,
      kAudioDeviceTransportTypeUnknown].contains(transport)
}

/// Which microphone to record, and why - the reason is worth printing, because
/// picking one by hand means knowing which room you are in, and the answer
/// changes when you plug something in or walk away from the desk.
func chooseMic(_ want: String?) -> (id: AudioObjectID, name: String, why: String)? {
    let devices = inputDevices()
    if let want {
        if let m = devices.first(where: { $0.name.localizedCaseInsensitiveContains(want) }) {
            return (m.id, m.name, "asked for")
        }
        print("no input device matching '\(want)' — falling back")
    }
    // The system default first. Picking the first external device instead cost
    // us every word we said on a run of calls: a USB dock enumerated ahead of
    // the real mic, offered an input that carries nothing, and the mic track
    // held 50 minutes of a 0.001 noise floor while the far end recorded fine.
    if let d = defaultInputDevice(), let m = devices.first(where: { $0.id == d }) {
        // BlackHole and the Zoom and FL Studio drivers all present themselves as
        // inputs, and routing work leaves one of them as the default for days.
        // None of them carries a voice, so the default is worth following only
        // when it is real hardware.
        if m.transport != kAudioDeviceTransportTypeVirtual {
            return (m.id, m.name, "system default input")
        }
        print("system default input '\(m.name)' is a virtual device — looking for hardware")
    }
    if let m = devices.first(where: { isExternal($0.transport) }) {
        return (m.id, m.name, "external — no system default input")
    }
    return nil
}

if args.contains("--list-mics") {
    for d in inputDevices() {
        print("\(d.name)\(isExternal(d.transport) ? "   [external]" : "")")
    }
    exit(0)
}

let wantMic = argValue("--mic")
// Opt-in only: macOS voice processing (VPIO) seizes the output device as its
// AEC reference and ducks it hard - on speakers it silences the meeting you
// are trying to hear, and it reported a bogus 8-channel input format here.
// Echo bleed is handled downstream instead, against the far track.
let useAEC = args.contains("--aec")
let wantBundle = argValue("--bundle") ?? "Chrome"
let seconds = Double(argValue("--seconds") ?? "") ?? 0     // 0 = until SIGINT
let title = argValue("--title")
let meetURL = argValue("--meet-url")
let baseDir = argValue("--dir")
    ?? FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Documents/Recordings/meetingd").path

let stamp: String = {
    let f = DateFormatter(); f.dateFormat = "yyyy-MM-dd-HHmmss"
    return f.string(from: Date())
}()
// Warm-up exists only to trigger TCC prompts; it must not litter Recordings.
let sessionDir: URL = args.contains("--warmup")
    ? URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("meetingd-warmup")
    : (argValue("--session").map { URL(fileURLWithPath: $0) }
       ?? URL(fileURLWithPath: baseDir).appendingPathComponent(stamp))
try? FileManager.default.createDirectory(at: sessionDir, withIntermediateDirectories: true)
let farURL = sessionDir.appendingPathComponent("far.wav")
let micURL = sessionDir.appendingPathComponent("mic.wav")
print("session: \(sessionDir.path)")
let pidFile = sessionDir.appendingPathComponent("capture.pid")
try? String(ProcessInfo.processInfo.processIdentifier).write(to: pidFile, atomically: true, encoding: .utf8)

let engine = AVAudioEngine()
var micDeviceName: String?
var micFile: AVAudioFile?
var micAllowed = false
let writeQ = DispatchQueue(label: "meetingd.write")
var micStarted: Date?
var farStarted: Date?

// ── far-end tap ─────────────────────────────────────────────────────────
struct Proc { let obj: AudioObjectID; let bundle: String; let output: Bool }
var matches: [Proc] = []
for o in processObjects() {
    let b = stringProp(o, kAudioProcessPropertyBundleID) ?? "unknown"
    guard b.localizedCaseInsensitiveContains(wantBundle) else { continue }
    matches.append(Proc(obj: o, bundle: b,
                        output: (u32Prop(o, kAudioProcessPropertyIsRunningOutput) ?? 0) != 0))
}
let playing = matches.filter { $0.output }
let chosen = playing.isEmpty ? matches : playing
let warmup = args.contains("--warmup")
if chosen.isEmpty && !warmup && args.contains("--tap-app") {
    print("no audio process matching '\(wantBundle)' — nothing to tap")
    exit(1)
}

// Tap everything but ourselves, rather than naming the meeting app's processes.
// A per-process tap is bound to the process objects that existed when it was
// made, so when Chrome moves its audio to a helper the tap never knew about,
// the tap keeps running and writes digital silence - no error, no callback, an
// eleven-minute hole in the middle of a recording. A global tap cannot be
// outrun that way. The cost is that a notification chime lands on the far
// track too, which is a far better failure than losing a quarter of the call.
let selfPID = UInt32(getpid())
let ownProcesses = processObjects().filter { u32Prop($0, kAudioProcessPropertyPID) == selfPID }

let tapDesc: CATapDescription
if args.contains("--tap-app") {
    print("far track: tapping \(chosen.count) \(wantBundle) process(es) only")
    tapDesc = CATapDescription(stereoMixdownOfProcesses: chosen.map { $0.obj })
} else {
    let playing = chosen.map { $0.bundle }.first ?? "nothing yet"
    print("far track: global tap (\(wantBundle) is \(chosen.isEmpty ? "not playing" : "playing as \(playing)"))")
    tapDesc = CATapDescription(stereoGlobalTapButExcludeProcesses: ownProcesses)
}
tapDesc.name = "meetingd-farend"
tapDesc.isPrivate = true
tapDesc.muteBehavior = .unmuted

var tapID = AudioObjectID(kAudioObjectUnknown)
guard AudioHardwareCreateProcessTap(tapDesc, &tapID) == noErr, tapID != kAudioObjectUnknown else {
    print("process tap failed — launch this from the .app via `open` so macOS can grant audio capture")
    exit(2)
}

let aggDict: [String: Any] = [
    kAudioAggregateDeviceNameKey: "meetingd-capture",
    kAudioAggregateDeviceUIDKey: UUID().uuidString,
    kAudioAggregateDeviceIsPrivateKey: true,
    kAudioAggregateDeviceIsStackedKey: false,
    kAudioAggregateDeviceMainSubDeviceKey: defaultOutputUID() ?? "",
    kAudioAggregateDeviceTapAutoStartKey: true,
    kAudioAggregateDeviceSubDeviceListKey: [] as [[String: Any]],
    kAudioAggregateDeviceTapListKey: [[
        kAudioSubTapUIDKey: tapDesc.uuid.uuidString,
        kAudioSubTapDriftCompensationKey: true,
    ]],
]
var aggID = AudioObjectID(kAudioObjectUnknown)
guard AudioHardwareCreateAggregateDevice(aggDict as CFDictionary, &aggID) == noErr else {
    print("aggregate device failed"); AudioHardwareDestroyProcessTap(tapID); exit(3)
}

var asbd = AudioStreamBasicDescription()
var fsz = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
var fa = paddr(kAudioDevicePropertyStreamFormat, kAudioObjectPropertyScopeInput)
AudioObjectGetPropertyData(aggID, &fa, 0, nil, &fsz, &asbd)

guard let farFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                    sampleRate: asbd.mSampleRate,
                                    channels: AVAudioChannelCount(max(asbd.mChannelsPerFrame, 1)),
                                    interleaved: true) else {
    print("bad far format"); exit(4)
}
var farFile: AVAudioFile?
do {
    farFile = try AVAudioFile(forWriting: farURL, settings: farFormat.settings,
                              commonFormat: .pcmFormatFloat32, interleaved: true)
    print(String(format: "far track: %.0f Hz, %d ch", asbd.mSampleRate, asbd.mChannelsPerFrame))
} catch {
    print("far file failed: \(error.localizedDescription)"); exit(5)
}

final class Counters: @unchecked Sendable {
    let lock = NSLock()
    var farFrames: Int64 = 0
    var farPeak: Float = 0
    var micFrames: Int64 = 0
    var micPeak: Float = 0
    var micEverNonZero = false
    // Loudest sample on each track for the whole session, kept so a mic that
    // was never really connected can be told apart from one you stayed quiet on.
    var micMax: Float = 0
    var farMax: Float = 0
}
let counters = Counters()

/// Pausing writes silence rather than skipping buffers. The two tracks are
/// aligned by position in the file, so dropping frames would slide everything
/// after the pause earlier and put your words under someone else's name.
nonisolated(unsafe) var micPaused: sig_atomic_t = 0

var procID: AudioDeviceIOProcID?
guard AudioDeviceCreateIOProcIDWithBlock(&procID, aggID, nil, { _, inData, _, _, _ in
    let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inData))
    guard let b = abl.first, let raw = b.mData, b.mDataByteSize > 0 else { return }
    let bytesPerFrame = 4 * Int(max(b.mNumberChannels, 1))
    let frames = Int(b.mDataByteSize) / bytesPerFrame
    guard frames > 0,
          let buf = AVAudioPCMBuffer(pcmFormat: farFormat, frameCapacity: AVAudioFrameCount(frames))
    else { return }
    buf.frameLength = AVAudioFrameCount(frames)
    memcpy(buf.audioBufferList.pointee.mBuffers.mData, raw, Int(b.mDataByteSize))

    var peak: Float = 0
    let s = raw.assumingMemoryBound(to: Float.self)
    for i in 0..<(frames * Int(b.mNumberChannels)) { peak = max(peak, abs(s[i])) }
    counters.lock.lock()
    counters.farFrames += Int64(frames); counters.farPeak = max(counters.farPeak, peak)
    counters.farMax = max(counters.farMax, peak)
    counters.lock.unlock()

    writeQ.async { try? farFile?.write(from: buf) }
}) == noErr, let procID else {
    print("IOProc failed"); exit(6)
}

farStarted = Date()
AudioDeviceStart(aggID, procID)

// The far end is already recording by now. Asking for microphone permission can
// block on a dialog for as long as the user takes to notice it, so it must not
// sit in front of the tap - that cost us the opening of a real meeting.
// ── microphone permission + engine ──────────────────────────────────────

func setUpMic() {
    micStarted = Date()
    let input = engine.inputNode
    // The system default input is often the built-in mic, which returns digital
    // silence when the lid is shut. Pick the device explicitly.
    let picked = chooseMic(wantMic)
    if let picked, let unit = input.audioUnit {
        var devID = picked.id
        let st = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice,
                                      kAudioUnitScope_Global, 0, &devID,
                                      UInt32(MemoryLayout<AudioDeviceID>.size))
        print(st == noErr ? "mic device: \(picked.name) (\(picked.why))"
                          : "could not select '\(picked.name)': OSStatus \(st)")
        if st == noErr { micDeviceName = picked.name }
    }
    // Speakers mean the far end bleeds into the mic. macOS's own voice
    // processing cancels it, using system output as the reference signal.
    // It forces mono and adds AGC + noise suppression, so --no-aec exists
    // to record raw for comparison.
    if useAEC {
        do {
            try input.setVoiceProcessingEnabled(true)
            print("echo cancellation: on — WARNING: this ducks your speaker output")
        } catch {
            print("echo cancellation unavailable: \(error.localizedDescription)")
        }
    } else {
        print("echo cancellation: off (bleed handled downstream)")
    }

    // inputFormat is the hardware format. outputFormat returns AVAudioEngine's
    // 44100/1ch default when the input chain was never realised - which yields
    // a tap that fires at the right rate but delivers pure silence.
    var micFormat = input.inputFormat(forBus: 0)
    if micFormat.sampleRate == 0 || micFormat.channelCount == 0 {
        micFormat = input.outputFormat(forBus: 0)
    }
    if picked == nil {
        let name = AVCaptureDevice.default(for: .audio)?.localizedName ?? "unknown"
        micDeviceName = name
        print("mic device: \(name) (AVFoundation default — CoreAudio named none)")
    }
    do {
        micFile = try AVAudioFile(forWriting: micURL,
                                  settings: micFormat.settings,
                                  commonFormat: .pcmFormatFloat32,
                                  interleaved: micFormat.isInterleaved)
        input.installTap(onBus: 0, bufferSize: 4096, format: micFormat) { buf, _ in
            var peak: Float = 0
            if let ch = buf.floatChannelData {
                for c in 0..<Int(buf.format.channelCount) {
                    for i in 0..<Int(buf.frameLength) { peak = max(peak, abs(ch[c][i])) }
                }
            }
            counters.lock.lock()
            counters.micPeak = micPaused != 0 ? 0 : max(counters.micPeak, peak)
            if micPaused == 0 { counters.micMax = max(counters.micMax, peak) }
            if peak > 0 { counters.micEverNonZero = true }
            counters.micFrames += Int64(buf.frameLength)
            counters.lock.unlock()
            if micPaused != 0, let ch = buf.floatChannelData {
                for c in 0..<Int(buf.format.channelCount) {
                    ch[c].update(repeating: 0, count: Int(buf.frameLength))
                }
            }
            writeQ.async { try? micFile?.write(from: buf) }
        }
        NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { _ in
            print("audio config changed — restarting mic engine")
            try? engine.start()
        }
        print(String(format: "mic track: %.0f Hz, %d ch", micFormat.sampleRate, micFormat.channelCount))
    } catch {
        print("mic file/tap failed: \(error.localizedDescription)")
        micFile = nil
    }
    if micFile != nil {
        do { try engine.start() }
        catch {
            print("engine.start failed: \(error.localizedDescription)")
            micFile = nil
        }
    }
}



AVCaptureDevice.requestAccess(for: .audio) { ok in
    micAllowed = ok
    print("microphone: \(ok ? "granted" : "DENIED")")
    if ok { setUpMic() } else { print("recording far end only") }
}

if warmup {
    // Clear both prompts ahead of time so a real meeting never waits on a dialog.
    Thread.sleep(forTimeInterval: 3)
    print("warmup done")
    try? FileManager.default.removeItem(at: sessionDir)
    AudioDeviceStop(aggID, procID)
    AudioDeviceDestroyIOProcID(aggID, procID)
    AudioHardwareDestroyAggregateDevice(aggID)
    AudioHardwareDestroyProcessTap(tapID)
    exit(0)
}


// ── run ─────────────────────────────────────────────────────────────────
nonisolated(unsafe) var stopFlag: sig_atomic_t = 0
signal(SIGINT) { _ in stopFlag = 1 }
signal(SIGTERM) { _ in stopFlag = 1 }
// The UI toggles the mic without disturbing the call: the far end still hears
// you, and only what lands in mic.wav changes.
signal(SIGUSR1) { _ in micPaused = micPaused == 0 ? 1 : 0 }

var micZeroWarned = false
var micDeadWarned = false
// Long enough that a quiet opening does not trip it, short enough to still
// save most of a meeting if you are watching the log.
let deadMicAfter: TimeInterval = 120
let deadMicLevel: Float = 0.05
// Spans of the recording where the mic was muted, as offsets in seconds. The
// transcript has a gap there and should be able to say why, rather than leave
// it looking like you sat in silence.
var mutes: [[Double]] = []
var mutedSince: Double?
let started = Date()
print("recording… (ctrl-C to stop)\n")
while stopFlag == 0 {
    if seconds > 0, Date().timeIntervalSince(started) >= seconds { break }
    Thread.sleep(forTimeInterval: 0.5)

    let now = Date().timeIntervalSince(started)
    if micPaused != 0, mutedSince == nil {
        mutedSince = now
        print("mic muted — still recording, the far end still hears you")
    } else if micPaused == 0, let from = mutedSince {
        mutes.append([from, now])
        mutedSince = nil
        print(String(format: "mic unmuted after %.0fs", now - from))
    }
    counters.lock.lock()
    let fp = counters.farPeak; counters.farPeak = 0
    let mp = counters.micPeak; counters.micPeak = 0
    counters.lock.unlock()
    func bar(_ v: Float) -> String {
        String(repeating: "█", count: Int(min(v, 1.0) * 20))
            .padding(toLength: 20, withPad: " ", startingAt: 0)
    }
    print(String(format: "far %.3f |%@|   mic %.3f |%@|", fp, bar(fp), mp, bar(mp)))
    // A live mic always has a noise floor. Frames arriving with peak exactly
    // zero means macOS is zeroing them - usually a TCC grant left stale by an
    // ad-hoc re-sign, which still reports "authorized".
    if !micZeroWarned, micAllowed, Date().timeIntervalSince(started) > 4 {
        counters.lock.lock(); let frames = counters.micFrames; counters.lock.unlock()
        if frames > 0 && counters.micEverNonZero == false {
            micZeroWarned = true
            print("""

                  WARNING: mic frames are arriving but every sample is zero.
                  Either the engine never bound to the hardware (check the
                  reported format matches the device), or the TCC grant is stale
                  after an ad-hoc re-sign: tccutil reset Microphone com.bgilpin.capture

                  """)
        }
    }
    // Exact zero is the rare failure. The common one is an input that is wired
    // up and carries nothing but its own hiss, which passes the test above and
    // leaves you out of your own transcript. Two minutes into a call the far
    // end has spoken, so a mic still sitting under a noise floor is the wrong
    // device, not a quiet room.
    if !micDeadWarned, micAllowed, Date().timeIntervalSince(started) > deadMicAfter {
        counters.lock.lock()
        let mx = counters.micMax, fx = counters.farMax
        counters.lock.unlock()
        if mx < deadMicLevel && fx > 0.1 {
            micDeadWarned = true
            // Our own aggregate and tap devices show up as inputs. Listing them
            // back as something to choose would be advice to record nothing.
            let others = inputDevices().map { $0.name }
                .filter { !$0.hasPrefix("CADefaultDeviceAggregate") && $0 != "meetingd-capture" }
                .joined(separator: ", ")
            let cause = mx == 0
                ? "Every sample is a hard zero, so macOS is muting us: the TCC grant is stale."
                : "That input carries only its own hiss, so it is probably a dock or a monitor."
            print("""

                  WARNING: '\(micDeviceName ?? "the mic")' has carried nothing but
                  noise for \(Int(deadMicAfter))s (peak \(String(format: "%.4f", mx))) while the far
                  end is loud. You are probably not being recorded.
                  \(cause)
                  Set the input in System Settings > Sound > Input, or pass
                  --mic <name>. Inputs here: \(others)

                  """)
        }
    }
}

AudioDeviceStop(aggID, procID)
AudioDeviceDestroyIOProcID(aggID, procID)
AudioHardwareDestroyAggregateDevice(aggID)
AudioHardwareDestroyProcessTap(tapID)
if micAllowed { engine.inputNode.removeTap(onBus: 0); engine.stop() }
writeQ.sync {}
farFile = nil
micFile = nil

try? FileManager.default.removeItem(at: pidFile)
let ended = Date()
let iso = ISO8601DateFormatter()
var sidecar: [String: Any] = [
    "started": iso.string(from: started),
    "ended": iso.string(from: ended),
    "duration_s": Int(ended.timeIntervalSince(started)),
    "far_track": "far.wav",
    "far_frames": counters.farFrames,
    "mic_track": micAllowed ? "mic.wav" : NSNull(),
    "tapped_bundle": wantBundle,
    "aec": useAEC,
    "mic_muted": mutes + (mutedSince.map { [[$0, ended.timeIntervalSince(started)]] } ?? []),
    "mic_frames": counters.micFrames,
    "mic_device": micDeviceName ?? NSNull(),
    "mic_peak": counters.micMax,
    "far_peak": counters.farMax,
    "mic_started": micStarted.map { iso.string(from: $0) } ?? NSNull(),
    "far_started": farStarted.map { iso.string(from: $0) } ?? NSNull(),
]
if let title { sidecar["title"] = title }
if let meetURL { sidecar["meet_url"] = meetURL }
if let d = try? JSONSerialization.data(withJSONObject: sidecar, options: .prettyPrinted) {
    try? d.write(to: sessionDir.appendingPathComponent("session.json"))
}

func sizeOf(_ u: URL) -> String {
    let n = ((try? FileManager.default.attributesOfItem(atPath: u.path))?[.size] as? Int) ?? 0
    return String(format: "%.1f MB", Double(n) / 1_048_576)
}
print("\nfar.wav  \(sizeOf(farURL))")
if micAllowed { print("mic.wav  \(sizeOf(micURL))") }
print("session.json written")
