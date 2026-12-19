import Foundation
import Combine
import QuartzCore

/// Live bridge between HeartBeatLens' 30 Hz optical processor and the
/// single-window OmniCardio inference used by each HeartBeatLens reading.
/// The scan coordinator remains the sole owner of scan timing/lifecycle.
@MainActor
final class CardioMonitorViewModel: ObservableObject {
    @Published private(set) var ppg: [Float] = []
    @Published private(set) var ppgTimestamps: [TimeInterval] = []
    @Published private(set) var ecg: [Float] = []
    @Published private(set) var abp: [Float] = []
    @Published private(set) var isInferring = false
    @Published private(set) var inferenceComplete = false
    @Published private(set) var inferenceMessage = "FINGER SCAN"
    @Published private(set) var inferenceDuration: TimeInterval = 0
    @Published private(set) var abpMetrics: CardioABPMetrics?
    @Published private(set) var ecgCodes: [Int32] = []
    @Published private(set) var abpCodes: [Int32] = []

    let modelSampleRate: Double = 125
    private let modelWindowCount = 500
    private let inputSampleRate: Double = 30
    private var samples: [(time: TimeInterval, value: Float)] = []
    private var inferenceService: CardioInferenceService?
    private var activeReadingID = UUID()
    private var inferenceTask: Task<Void, Never>?
    private var playbackTask: Task<Void, Never>?
    private var hasStartedInference = false

    var statusText: String {
        if isInferring { return "AI INFERENCE" }
        if inferenceComplete { return "LIVE · SYNCED" }
        return "FINGER SCAN"
    }

    /// Called by ScanFlowCoordinator's existing armForReading lifecycle hook.
    func beginReading() {
        activeReadingID = UUID()
        inferenceTask?.cancel()
        playbackTask?.cancel()
        inferenceTask = nil
        playbackTask = nil
        samples.removeAll(keepingCapacity: true)
        hasStartedInference = false
        isInferring = false
        inferenceComplete = false
        inferenceMessage = "FINGER SCAN"
        inferenceDuration = 0
        ppg.removeAll(keepingCapacity: true)
        ppgTimestamps.removeAll(keepingCapacity: true)
        ecg.removeAll(keepingCapacity: true)
        abp.removeAll(keepingCapacity: true)
        ecgCodes.removeAll(keepingCapacity: true)
        abpCodes.removeAll(keepingCapacity: true)
        abpMetrics = nil
    }

    /// Feed the existing causal-filter output. The PPG trace remains live;
    /// inference samples are collected only during a valid recording phase.
    func ingest(
        timestamp: TimeInterval,
        normalizedSample: Float,
        phase: PPGPipelinePhase,
        signalQuality: Double,
        isOverPressed: Bool
    ) {
        guard normalizedSample.isFinite else { return }

        ppg.append(min(0.98, max(0.02, 0.5 + normalizedSample * 0.48)))
        // Use the same monotonic clock as LCDWaveform/CACurrentMediaTime.
        // AVCapture PTS remains separate for resampling and model timing.
        let displayTimestamp = CACurrentMediaTime()
        ppgTimestamps.append(displayTimestamp)
        // Keep a little over five seconds for a continuous live sweep.
        while let first = ppgTimestamps.first, displayTimestamp - first > 5.5 {
            ppgTimestamps.removeFirst()
            ppg.removeFirst()
        }

        guard !hasStartedInference else { return }
        guard phase == .recording, signalQuality >= 0.30, !isOverPressed else {
            samples.removeAll(keepingCapacity: true)
            return
        }

        if let last = samples.last, timestamp <= last.time { return }
        samples.append((timestamp, normalizedSample))

        // 30 Hz optical samples: include both endpoints of a 4 s window.
        guard let first = samples.first, timestamp - first.time >= 4.0,
              samples.count >= 100 else { return }

        let window = makeModelWindow(from: samples, start: first.time)
        guard window.count == modelWindowCount,
              window.allSatisfy(\.isFinite) else { return }

        hasStartedInference = true
        let readingID = activeReadingID
        isInferring = true
        inferenceMessage = "ECG / ABP · ONE WINDOW"
        inferenceTask = Task { [weak self] in
            guard let self else { return }
            do {
                let service: CardioInferenceService
                if let existing = self.inferenceService {
                    service = existing
                } else {
                    let created = try await Task.detached(priority: .userInitiated) {
                        try CardioInferenceService()
                    }.value
                    guard self.activeReadingID == readingID else { return }
                    self.inferenceService = created
                    service = created
                }

                let result = try await service.infer(ppgWindow: window)
                guard self.activeReadingID == readingID else { return }
                guard result.ecg.count == self.modelWindowCount,
                      result.abp.count == self.modelWindowCount,
                      result.ecg.allSatisfy(\.isFinite),
                      result.abp.allSatisfy(\.isFinite) else {
                    throw CardioPipelineError.invalidModelOutput("ECG / ABP output must contain 500 finite samples.")
                }

                self.ecg = result.ecg
                self.abp = result.abp
                self.ecgCodes = result.ecgCodes
                self.abpCodes = result.abpCodes
                self.inferenceDuration = result.inferenceDuration
                self.abpMetrics = try? CardioABPMetrics(waveformMMHg: result.abp)
                self.isInferring = false
                self.inferenceComplete = true
                self.inferenceMessage = "AI-EST. · SYNCED"
                self.startSynchronizedPlayback(ecgWindow: result.ecg, abpWindow: result.abp, readingID: readingID)
            } catch is CancellationError {
                guard self.activeReadingID == readingID else { return }
                self.isInferring = false
            } catch {
                guard self.activeReadingID == readingID else { return }
                self.isInferring = false
                self.inferenceMessage = "INFERENCE UNAVAILABLE"
            }
        }
    }

    /// Preserve test2's one-inference synchronized ECG/ABP display cadence.
    /// PPG remains the live camera trace and is never replaced by the inference input window.
    private func startSynchronizedPlayback(
        ecgWindow: [Float],
        abpWindow: [Float],
        readingID: UUID
    ) {
        playbackTask?.cancel()
        playbackTask = Task { [weak self] in
            guard let self else { return }
            let ticks = 30 * 5
            let samplesPerTick = 25 // 125 Hz / 5 updates per second
            for tick in 0..<ticks {
                guard !Task.isCancelled, self.activeReadingID == readingID else { return }
                let offset = (tick * samplesPerTick) % self.modelWindowCount
                self.ecg = Self.rotated(ecgWindow, by: offset)
                self.abp = Self.rotated(abpWindow, by: offset)
                try? await Task.sleep(nanoseconds: 200_000_000)
            }
            if self.activeReadingID == readingID { self.playbackTask = nil }
        }
    }

    func fingerRemoved() {
        let alreadyInferredThisReading = inferenceComplete || hasStartedInference
        activeReadingID = UUID() // invalidate any inference still returning from Core ML
        inferenceTask?.cancel()
        playbackTask?.cancel()
        inferenceTask = nil
        playbackTask = nil
        samples.removeAll(keepingCapacity: true)
        isInferring = false
        inferenceComplete = false
        inferenceMessage = "FINGER SCAN"
        // Keep the completed model output available for the report/history layer.
        // A new beginReading() owns clearing the previous reading before capture starts.
        if !alreadyInferredThisReading {
            ppg.removeAll(keepingCapacity: true)
            ppgTimestamps.removeAll(keepingCapacity: true)
            ecg.removeAll(keepingCapacity: true)
            abp.removeAll(keepingCapacity: true)
            ecgCodes.removeAll(keepingCapacity: true)
            abpCodes.removeAll(keepingCapacity: true)
            abpMetrics = nil
        }
        // Do not run a second model pass if this reading already consumed its
        // one allowed inference. A new Coordinator reading re-arms the bridge.
        hasStartedInference = alreadyInferredThisReading
    }

    func stop(preservingLatestResult: Bool = false) {
        activeReadingID = UUID()
        inferenceTask?.cancel()
        playbackTask?.cancel()
        inferenceTask = nil
        playbackTask = nil
        isInferring = false
        if !preservingLatestResult {
            ppg.removeAll()
            ppgTimestamps.removeAll()
            ecg.removeAll()
            abp.removeAll()
            ecgCodes.removeAll()
            abpCodes.removeAll()
            abpMetrics = nil
            inferenceComplete = false
            inferenceMessage = "FINGER SCAN"
        }
        samples.removeAll()
    }

    private func makeModelWindow(
        from source: [(time: TimeInterval, value: Float)],
        start: TimeInterval
    ) -> [Float] {
        guard source.count >= 2, let last = source.last, last.time - start >= 4.0 else { return [] }
        var output = [Float](repeating: 0, count: modelWindowCount)
        var right = 1
        for index in 0..<modelWindowCount {
            let targetTime = start + Double(index) / modelSampleRate
            while right < source.count - 1 && source[right].time < targetTime { right += 1 }
            let left = max(0, right - 1)
            let a = source[left]
            let b = source[right]
            let span = max(0.000_001, b.time - a.time)
            let fraction = Float(min(1, max(0, (targetTime - a.time) / span)))
            let filtered = a.value + (b.value - a.value) * fraction
            // CausalPPGBiquadFilter emits [-1, 1]. Map to the bounded
            // [0.02, 0.98] input range used by test2's PPG fixture. The model
            // itself remains untouched; validate this input convention on-device.
            output[index] = min(0.98, max(0.02, 0.5 + filtered * 0.48))
        }
        return output
    }

    private static func rotated(_ values: [Float], by offset: Int) -> [Float] {
        guard !values.isEmpty else { return [] }
        let shift = ((offset % values.count) + values.count) % values.count
        return shift == 0 ? values : Array(values[shift...]) + Array(values[..<shift])
    }
}
