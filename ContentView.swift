
import SwiftUI
import CoreML

struct ContentView: View {

    @State private var isRunning = false
    @State private var ppg: [Float] = []
    @State private var ecg: [Float] = []
    @State private var generatedCodes: [Int32] = []
    @State private var errorMessage: String?
    @State private var elapsedTime: Double = 0
    @State private var hasRun = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 22) {

                    header

                    Button {
                        runInference()
                    } label: {
                        HStack(spacing: 10) {
                            if isRunning {
                                ProgressView()
                                    .tint(.white)
                            } else {
                                Image(systemName: "waveform.path.ecg")
                            }

                            Text(isRunning ? "Processing..." : "Run PPG → ECG")
                                .fontWeight(.semibold)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 16)
                        .background(Color.blue)
                        .foregroundStyle(.white)
                        .clipShape(RoundedRectangle(cornerRadius: 14))
                    }
                    .disabled(isRunning)

                    if hasRun {
                        metrics

                        waveformCard(
                            title: "Input PPG",
                            subtitle: "Synthetic signal · 500 samples",
                            values: ppg,
                            color: .cyan
                        )

                        waveformCard(
                            title: "Generated ECG",
                            subtitle: "CardioLM output · 500 samples",
                            values: ecg,
                            color: .green
                        )

                        Text("Generated \(generatedCodes.count) discrete ECG tokens")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        emptyState
                    }

                    if let errorMessage {
                        Text(errorMessage)
                            .font(.footnote)
                            .foregroundStyle(.red)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                .padding()
            }
            .background(Color(uiColor: .systemGroupedBackground))
            .navigationTitle("OmniCardio")
            .navigationBarTitleDisplayMode(.inline)
        }
    }

    private var header: some View {
        VStack(spacing: 8) {
            Image(systemName: "heart.text.square.fill")
                .font(.system(size: 42))
                .foregroundStyle(.red)

            Text("PPG to ECG")
                .font(.title2.bold())

            Text("On-device Core ML inference")
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 12)
    }

    private var emptyState: some View {
        VStack(spacing: 12) {
            Image(systemName: "waveform.path")
                .font(.system(size: 42))
                .foregroundStyle(.secondary)

            Text("Ready to test")
                .font(.headline)

            Text("Generate a synthetic PPG signal and reconstruct an ECG waveform using the three Core ML models.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 55)
    }

    private var metrics: some View {
        HStack(spacing: 12) {
            metricCard(
                title: "ECG Samples",
                value: "\(ecg.count)"
            )

            metricCard(
                title: "Tokens",
                value: "\(generatedCodes.count)"
            )

            metricCard(
                title: "Inference",
                value: String(format: "%.2f s", elapsedTime)
            )
        }
    }

    private func metricCard(title: String, value: String) -> some View {
        VStack(spacing: 6) {
            Text(value)
                .font(.title3.bold())
                .monospacedDigit()

            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 14)
        .background(.background)
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private func waveformCard(
        title: String,
        subtitle: String,
        values: [Float],
        color: Color
    ) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text(title)
                    .font(.headline)

                Text(subtitle)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            WaveformView(values: values, color: color)
                .frame(height: 160)
                .padding(.vertical, 4)
        }
        .padding()
        .background(.background)
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }


    private func runInference() {
        guard !isRunning else { return }

        isRunning = true
        errorMessage = nil

        Task {
            let start = Date()

            do {
                let input = OmniCardioPipeline.makeSyntheticPPG()
                let pipeline = try OmniCardioPipeline()

                let output = try pipeline.predict(
                    ppg: input,
                    taskID: 2
                )

                ppg = input
                ecg = output.ecg
                generatedCodes = output.generatedCodes
                elapsedTime = Date().timeIntervalSince(start)
                hasRun = true

            } catch {
                errorMessage = error.localizedDescription
            }

            isRunning = false
        }
    }

}

struct WaveformView: View {

    let values: [Float]
    let color: Color

    var body: some View {
        GeometryReader { geometry in
            ZStack {
                // Center reference line
                Path { path in
                    path.move(to: CGPoint(x: 0, y: geometry.size.height / 2))
                    path.addLine(to: CGPoint(
                        x: geometry.size.width,
                        y: geometry.size.height / 2
                    ))
                }
                .stroke(
                    Color.secondary.opacity(0.2),
                    style: StrokeStyle(lineWidth: 1, dash: [4, 4])
                )

                waveformPath(in: geometry.size)
                    .stroke(
                        color,
                        style: StrokeStyle(
                            lineWidth: 2,
                            lineCap: .round,
                            lineJoin: .round
                        )
                    )
            }
        }
    }

    private func waveformPath(in size: CGSize) -> Path {
        var path = Path()

        guard values.count > 1 else {
            return path
        }

        let minimum = values.min() ?? 0
        let maximum = values.max() ?? 1
        let range = max(maximum - minimum, 0.000001)

        let verticalPadding: CGFloat = 12
        let usableHeight = size.height - verticalPadding * 2

        for index in values.indices {
            let x = CGFloat(index) / CGFloat(values.count - 1) * size.width

            let normalized = CGFloat(
                (values[index] - minimum) / range
            )

            let y = verticalPadding + (1 - normalized) * usableHeight

            let point = CGPoint(x: x, y: y)

            if index == 0 {
                path.move(to: point)
            } else {
                path.addLine(to: point)
            }
        }

        return path
    }
}

#Preview {
    ContentView()
}
