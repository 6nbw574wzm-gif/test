import SwiftUI
import QuartzCore

/// Recessed monochrome LCD. PPG is a live timestamp-driven sweep; ECG and ABP are AI estimates.
struct CardioLCDView: View {
    let fingerPresent: Bool
    let bpm: Double?
    let signalQuality: Double
    let ppg: [Float]
    let ppgTimestamps: [TimeInterval]
    let ecg: [Float]
    let abp: [Float]
    let inferenceStatus: String

    private let ink = Color(red: 0.025, green: 0.085, blue: 0.035)
    private let grid = Color(red: 0.20, green: 0.29, blue: 0.18)
    private let paper = Color(red: 0.74, green: 0.80, blue: 0.67)

    var body: some View {
        GeometryReader { proxy in
            let compact = proxy.size.height < 350
            VStack(spacing: 0) {
                header(compact: compact)
                rule
                metrics(compact: compact)
                rule
                VStack(spacing: 0) {
                    waveformRow(title: "PPG", subtitle: "OPTICAL\nPULSE", height: rowHeight(proxy.size.height, compact: compact), values: fingerPresent ? ppg : [], timestamps: fingerPresent ? ppgTimestamps : [], live: true, range: 0...1)
                    waveformRow(title: "ECG", subtitle: "AI-EST.", height: rowHeight(proxy.size.height, compact: compact), values: fingerPresent ? ecg : [], timestamps: [], live: false, range: nil)
                    waveformRow(title: "ABP", subtitle: "AI-EST.", height: rowHeight(proxy.size.height, compact: compact), values: fingerPresent ? abp : [], timestamps: [], live: false, range: nil)
                }
                rule
                footer(compact: compact)
            }
            .padding(.vertical, compact ? 5 : 8)
            .background(LinearGradient(colors: [Color(red: 0.82, green: 0.87, blue: 0.75), paper, Color(red: 0.73, green: 0.81, blue: 0.67)], startPoint: .topLeading, endPoint: .bottomTrailing))
            .overlay {
                // Subtle phosphor/LCD pixel texture; keep it visible but never muddy the traces.
                Canvas { context, size in
                    var scanlines = Path()
                    stride(from: CGFloat(1), through: size.height, by: 2.6).forEach { y in
                        scanlines.move(to: CGPoint(x: 0, y: y))
                        scanlines.addLine(to: CGPoint(x: size.width, y: y))
                    }
                    context.stroke(scanlines, with: .color(ink.opacity(0.035)), lineWidth: 0.45)
                    var pixels = Path()
                    stride(from: CGFloat(2), through: size.width, by: 3.2).forEach { x in
                        stride(from: CGFloat(2), through: size.height, by: 3.2).forEach { y in
                            pixels.addEllipse(in: CGRect(x: x, y: y, width: 0.55, height: 0.55))
                        }
                    }
                    context.fill(pixels, with: .color(ink.opacity(0.025)))
                }
                .allowsHitTesting(false)
                RoundedRectangle(cornerRadius: 8).stroke(Color.black.opacity(0.86), lineWidth: 2)
                RoundedRectangle(cornerRadius: 6).stroke(Color.white.opacity(0.42), lineWidth: 0.8).padding(3)
            }
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .shadow(color: .black.opacity(0.35), radius: 5, y: 3)
        }
    }

    private func header(compact: Bool) -> some View {
        HStack(spacing: 7) {
            Text("CARDIO MONITOR")
                .font(.system(size: compact ? 16 : 18, weight: .black, design: .monospaced))
                .tracking(-0.8)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            Spacer(minLength: 3)
            Circle().fill(fingerPresent ? Color.green : ink.opacity(0.45)).frame(width: 8, height: 8)
            Text(fingerPresent ? (inferenceStatus == "AI-EST. · SYNCED" ? "LIVE" : "SCAN") : "LIVE")
                .font(.system(size: compact ? 11 : 12, weight: .heavy, design: .monospaced))
                .padding(.horizontal, 8).padding(.vertical, 4)
                .background(ink).foregroundStyle(Color(red: 0.83, green: 0.91, blue: 0.77))
            Image(systemName: "battery.100")
                .font(.system(size: compact ? 17 : 20, weight: .medium))
        }
        .foregroundStyle(ink)
        .padding(.horizontal, 13)
        .padding(.vertical, compact ? 5 : 8)
    }

    private var rule: some View { Rectangle().fill(ink.opacity(0.78)).frame(height: 1) }

    private func metrics(compact: Bool) -> some View {
        // Never convert a non-finite model value directly to Int: early inference
        // frames can be unavailable, and Int(NaN) would trap the UI process.
        let bpmValue = bpm.flatMap { value -> Int? in
            guard value.isFinite else { return nil }
            return Int(min(240, max(25, value)).rounded())
        }
        let signalPercent: Int? = signalQuality.isFinite
            ? Int((min(1, max(0, signalQuality)) * 100).rounded()) : nil
        return HStack(spacing: 0) {
            HStack(alignment: .lastTextBaseline, spacing: compact ? 5 : 7) {
                Image(systemName: "heart.fill")
                    .font(.system(size: compact ? 24 : 30))
                    .foregroundStyle(ink)
                    .alignmentGuide(.lastTextBaseline) { d in d[.bottom] - 4 }
                Text(bpmValue.map(String.init) ?? "—")
                    .font(.system(size: compact ? 48 : 64, weight: .bold, design: .monospaced))
                    .monospacedDigit()
                    .contentTransition(.numericText())
                    .animation(.snappy(duration: 0.28), value: bpmValue)
                    .minimumScaleFactor(0.58)
                    .lineLimit(1)
                Text("BPM")
                    .font(.system(size: compact ? 13 : 19, weight: .bold, design: .monospaced))
                    .padding(.leading, 1)
            }
            .foregroundStyle(ink)
            .frame(maxWidth: .infinity, alignment: .center)

            Rectangle().fill(ink.opacity(0.75)).frame(width: 1, height: compact ? 58 : 68)

            HStack(alignment: .center, spacing: compact ? 7 : 11) {
                HStack(alignment: .bottom, spacing: compact ? 2 : 3) {
                    ForEach(0..<5, id: \.self) { index in
                        RoundedRectangle(cornerRadius: 1)
                            .fill(ink)
                            .frame(width: compact ? 4 : 6, height: CGFloat(8 + index * (compact ? 5 : 7)))
                    }
                }
                VStack(alignment: .leading, spacing: -2) {
                    Text(fingerPresent ? signalPercent.map { "\($0)%" } ?? "—" : "—")
                        .font(.system(size: compact ? 27 : 37, weight: .bold, design: .monospaced))
                        .monospacedDigit()
                        .minimumScaleFactor(0.62)
                        .lineLimit(1)
                    Text("SIGNAL")
                        .font(.system(size: compact ? 10 : 13, weight: .bold, design: .monospaced))
                }
            }
            .foregroundStyle(ink)
            .frame(maxWidth: .infinity)
        }
        .frame(height: compact ? 76 : 88)
        .padding(.horizontal, 7)
    }

    private func rowHeight(_ totalHeight: CGFloat, compact: Bool) -> CGFloat {
        max(compact ? 54 : 64, (totalHeight - (compact ? 184 : 202)) / 3)
    }

    private func waveformRow(title: String, subtitle: String, height: CGFloat, values: [Float], timestamps: [TimeInterval], live: Bool, range: ClosedRange<Float>?) -> some View {
        HStack(spacing: 7) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 18, weight: .black, design: .monospaced))
                Text(subtitle).font(.system(size: 9, weight: .bold, design: .monospaced)).lineSpacing(-1)
            }
            .foregroundStyle(ink)
            .frame(width: 54, alignment: .leading)
            LCDWaveform(values: values, timestamps: timestamps, isLive: live, fixedRange: range, ink: ink, grid: grid)
                .frame(height: max(42, height - 8))
        }
        .padding(.horizontal, 11)
        .padding(.vertical, 4)
        .frame(maxWidth: .infinity)
        .overlay(alignment: .bottom) { Rectangle().fill(ink.opacity(0.68)).frame(height: 0.8) }
    }

    private func footer(compact: Bool) -> some View {
        HStack {
            Text("PPG → ECG → ABP")
            Spacer(minLength: 4)
            Rectangle().fill(ink.opacity(0.7)).frame(width: 1, height: 20)
            Spacer(minLength: 4)
            Text(fingerPresent ? "AI-EST." : "FINGER SCAN")
        }
        .font(.system(size: compact ? 12 : 14, weight: .heavy, design: .monospaced))
        .foregroundStyle(ink)
        .padding(.horizontal, 13)
        .padding(.vertical, compact ? 6 : 9)
    }
}

private struct LCDWaveform: View {
    let values: [Float]
    let timestamps: [TimeInterval]
    let isLive: Bool
    let fixedRange: ClosedRange<Float>?
    let ink: Color
    let grid: Color
    private let visibleSeconds: TimeInterval = 2.45

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: !isLive)) { _ in
            Canvas { context, size in
                var gridPath = Path()
                stride(from: CGFloat(0), through: size.width, by: 11).forEach { x in
                    gridPath.move(to: CGPoint(x: x, y: 0)); gridPath.addLine(to: CGPoint(x: x, y: size.height))
                }
                stride(from: CGFloat(0), through: size.height, by: 8).forEach { y in
                    gridPath.move(to: CGPoint(x: 0, y: y)); gridPath.addLine(to: CGPoint(x: size.width, y: y))
                }
                context.stroke(gridPath, with: .color(grid.opacity(0.34)), lineWidth: 0.45)

                let baseline = size.height * 0.52
                guard values.count > 1 else {
                    var line = Path(); line.move(to: CGPoint(x: 0, y: baseline)); line.addLine(to: CGPoint(x: size.width, y: baseline))
                    context.stroke(line, with: .color(ink), style: StrokeStyle(lineWidth: 1.65, lineCap: .round))
                    return
                }

                let finite = values.filter(\.isFinite)
                guard finite.count > 1 else { return }
                let low: Float
                let high: Float
                if let fixedRange { low = fixedRange.lowerBound; high = fixedRange.upperBound }
                else {
                    let sorted = finite.sorted()
                    low = sorted[max(0, sorted.count / 50)]
                    high = sorted[min(sorted.count - 1, sorted.count * 49 / 50)]
                }
                let span = max(0.0001, high - low)
                var path = Path()
                var hasPoint = false
                let now = CACurrentMediaTime()
                if isLive, timestamps.count == values.count {
                    // Timestamp-domain sweep. Never paint a permanent centreline.
                    // Break the path across dropped-frame gaps rather than drawing
                    // misleading long diagonals between unrelated camera samples.
                    var previousTimestamp: TimeInterval?
                    for index in values.indices {
                        let timestamp = timestamps[index]
                        let age = now - timestamp
                        guard age >= 0, age <= visibleSeconds, values[index].isFinite else { continue }
                        let x = size.width - CGFloat(age / visibleSeconds) * size.width
                        let normalized = min(1, max(0, (values[index] - low) / span))
                        let y = size.height - CGFloat(normalized) * (size.height - 8) - 4
                        let point = CGPoint(x: x, y: y)
                        if let previousTimestamp, timestamp - previousTimestamp > 0.12 {
                            path.move(to: point)
                        } else if !hasPoint {
                            path.move(to: point)
                        } else {
                            path.addLine(to: point)
                        }
                        previousTimestamp = timestamp
                        hasPoint = true
                    }
                    // Only show a quiet baseline before the first valid live sample.
                    if !hasPoint {
                        path.move(to: CGPoint(x: 0, y: baseline))
                        path.addLine(to: CGPoint(x: size.width, y: baseline))
                    }
                } else {
                    let displayValues: [Float]
                    if values.count >= 200 {
                        let start = values.count / 5
                        let count = max(2, values.count * 3 / 5)
                        displayValues = Array(values[start..<min(values.count, start + count)])
                    } else {
                        displayValues = values
                    }
                    for (index, rawValue) in displayValues.enumerated() {
                        let value = rawValue.isFinite ? rawValue : low
                        let normalized = min(1, max(0, (value - low) / span))
                        let y = size.height - CGFloat(normalized) * (size.height - 8) - 4
                        let point = CGPoint(x: CGFloat(index) / CGFloat(max(1, displayValues.count - 1)) * size.width, y: y)
                        if index == 0 { path.move(to: point) } else { path.addLine(to: point) }
                    }
                }
                context.stroke(path, with: .color(ink), style: StrokeStyle(lineWidth: isLive ? 1.9 : 2.0, lineCap: .round, lineJoin: .round))
            }
            .clipped()
        }
    }
}
