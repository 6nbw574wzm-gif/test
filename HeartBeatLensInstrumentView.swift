import SwiftUI
import Metal

/// Full-bleed instrument composition. Camera/scan ownership remains in HeartBeatLens;
/// this view only composes the microscope optics, existing Metal shader and LCD.
struct HeartBeatLensInstrumentView: View {
    let cameraEngine: ZeroCopyCameraEngine
    let metalDevice: MTLDevice?
    let renderBridge: VascularRenderStateBridge
    let thermalProfile: ThermalRenderProfile
    let fingerPresent: Bool
    let bpm: Double?
    let signalQuality: Double
    let ppg: [Float]
    let ppgTimestamps: [TimeInterval]
    let ecg: [Float]
    let abp: [Float]
    let inferenceStatus: String

    private let chassis = Color(red: 0.025, green: 0.029, blue: 0.034)

    var body: some View {
        GeometryReader { proxy in
            let width = proxy.size.width
            let height = proxy.size.height
            let topInset = max(58, proxy.safeAreaInsets.top + 6)
            let lensSize = min(width * 0.91, height * 0.395)
            let lcdHeight = min(width * 1.08, max(360, height * 0.505))
            let lensLCDGap = max(18, height * 0.018)

            ZStack(alignment: .top) {
                carbonFiberBackground

                // Deliberately no outer rounded outline, inset border or edge vignette:
                // the carbon-fibre chassis runs edge-to-edge under the system areas.
                VStack(spacing: 0) {
                    Color.clear.frame(height: topInset)
                    microscopeLens(outerSize: lensSize)
                        .frame(width: lensSize, height: lensSize)
                    Color.clear.frame(height: lensLCDGap)
                    lcdHousing
                        .frame(height: lcdHeight)
                        .frame(maxWidth: .infinity)
                        .padding(.horizontal, width * 0.020)
                    Spacer(minLength: max(0, height * 0.008))
                }
                .frame(width: width, height: height, alignment: .top)

            }
            .frame(width: width, height: height)
            .clipped()
        }
        .background(chassis)
        .ignoresSafeArea()
    }

    private func microscopeLens(outerSize: CGFloat) -> some View {
        let glassSize = outerSize * 0.785
        return ZStack {
            // Deep machined outer shadow.
            Circle()
                .fill(Color.black)
                .shadow(color: .black.opacity(0.95), radius: outerSize * 0.025, y: outerSize * 0.018)

            // Small machined side lugs make the lens read as a physical optical assembly.
            HStack {
                Capsule()
                    .fill(LinearGradient(colors: [Color(white: 0.72), Color(white: 0.12), Color(white: 0.48)], startPoint: .top, endPoint: .bottom))
                    .frame(width: outerSize * 0.035, height: outerSize * 0.105)
                    .overlay(Capsule().stroke(Color.white.opacity(0.38), lineWidth: 0.8))
                Spacer()
                Capsule()
                    .fill(LinearGradient(colors: [Color(white: 0.72), Color(white: 0.12), Color(white: 0.48)], startPoint: .top, endPoint: .bottom))
                    .frame(width: outerSize * 0.035, height: outerSize * 0.105)
                    .overlay(Capsule().stroke(Color.white.opacity(0.38), lineWidth: 0.8))
            }
            .padding(.horizontal, -outerSize * 0.012)

            // Wide, stepped brushed-metal bezel (the reference has a substantial lens body).
            Circle()
                .fill(AngularGradient(
                    colors: [Color(white: 0.78), Color(white: 0.20), Color(white: 0.54), Color(white: 0.10), Color(white: 0.70), Color(white: 0.24), Color(white: 0.78)],
                    center: .center
                ))
                .padding(outerSize * 0.018)
                .overlay(Circle().stroke(Color.white.opacity(0.68), lineWidth: 1.1).padding(outerSize * 0.018))

            Circle()
                .fill(LinearGradient(colors: [Color(white: 0.08), Color(white: 0.30), Color(white: 0.035), Color(white: 0.22)], startPoint: .topLeading, endPoint: .bottomTrailing))
                .padding(outerSize * 0.052)
                .overlay(Circle().stroke(Color.black.opacity(0.95), lineWidth: 2).padding(outerSize * 0.052))

            Circle()
                .fill(LinearGradient(colors: [Color(white: 0.64), Color(white: 0.12), Color(white: 0.40), Color(white: 0.08), Color(white: 0.72)], startPoint: .topLeading, endPoint: .bottomTrailing))
                .padding(outerSize * 0.078)
                .overlay(Circle().stroke(Color.white.opacity(0.55), lineWidth: 1).padding(outerSize * 0.078))
 
            Circle()
                .fill(Color(white: 0.035))
                .padding(outerSize * 0.094)
                .overlay(Circle().stroke(Color.white.opacity(0.20), lineWidth: 0.8).padding(outerSize * 0.094))


            Circle()
                .fill(Color(red: 0.006, green: 0.008, blue: 0.012))
                .padding(outerSize * 0.108)
                .overlay(Circle().stroke(Color.black, lineWidth: 2).padding(outerSize * 0.108))

            // Fine machined retaining grooves: separate highlights make the bezel
            // read as nested metal components instead of a stack of flat strokes.
            Circle()
                .stroke(LinearGradient(colors: [Color.white.opacity(0.78), Color.black.opacity(0.82), Color.white.opacity(0.28), Color.black.opacity(0.9)], startPoint: .topLeading, endPoint: .bottomTrailing), lineWidth: max(1.2, outerSize * 0.004))
                .padding(outerSize * 0.067)
            Circle()
                .stroke(Color.white.opacity(0.22), lineWidth: max(0.7, outerSize * 0.0018))
                .padding(outerSize * 0.101)
            Circle()
                .stroke(LinearGradient(colors: [.white.opacity(0.48), .clear, .black.opacity(0.75)], startPoint: .topLeading, endPoint: .bottomTrailing), lineWidth: max(1, outerSize * 0.003))
                .padding(outerSize * 0.112)

            ZStack {
                FullScreenCameraEVMPreviewView(cameraEngine: cameraEngine, evmOverlayOpacity: 0)
                    .frame(width: glassSize, height: glassSize)
                    .clipShape(Circle())
                    .opacity(fingerPresent ? 0 : 1)

                ProceduralVascularMetalView(
                    device: metalDevice,
                    renderBridge: renderBridge,
                    thermalProfile: thermalProfile,
                    isPaused: !fingerPresent
                )
                .frame(width: glassSize, height: glassSize)
                .clipShape(Circle())
                .opacity(fingerPresent ? 1 : 0)

                // Multi-layer optical glass: restrained reflection, inner bevel and vignette.
                Circle().fill(RadialGradient(
                    colors: [.clear, .clear, .black.opacity(0.34)],
                    center: .center,
                    startRadius: glassSize * 0.27,
                    endRadius: glassSize * 0.53
                ))
                Circle().fill(LinearGradient(
                    colors: [.white.opacity(0.18), .white.opacity(0.035), .clear, .clear, .white.opacity(0.12)],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                ))
                Circle().stroke(LinearGradient(
                    colors: [.white.opacity(0.62), .clear, .white.opacity(0.12)],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                ), lineWidth: 1.5)
            }
            .frame(width: glassSize, height: glassSize)
            .clipShape(Circle())
            .overlay(Circle().stroke(Color.black.opacity(0.98), lineWidth: 2.2))
            .shadow(color: .black.opacity(0.85), radius: 7, y: 3)

            // Precision scale sits on the inner metal ring, not over the vessel artwork.
            LensTickMarks()
                .stroke(Color.white.opacity(0.68), style: StrokeStyle(lineWidth: 0.9, lineCap: .round))
                .padding(outerSize * 0.105)
            lensScaleLabels(size: outerSize)

            Circle().trim(from: 0.03, to: 0.19)
                .stroke(Color.white.opacity(0.70), style: StrokeStyle(lineWidth: 2.2, lineCap: .round))
                .rotationEffect(.degrees(205))
                .padding(outerSize * 0.025)
            Circle().trim(from: 0.54, to: 0.70)
                .stroke(Color(red: 0.62, green: 0.70, blue: 0.82).opacity(0.72), style: StrokeStyle(lineWidth: 2, lineCap: .round))
                .rotationEffect(.degrees(10))
                .padding(outerSize * 0.025)
        }
        .frame(width: outerSize, height: outerSize)
    }

    private func lensScaleLabels(size: CGFloat) -> some View {
        VStack {
            HStack { Text("30"); Spacer(); Text("0") }
            Spacer()
            HStack { Text("40"); Spacer(); Text("230") }
        }
        .font(.system(size: max(10, size * 0.026), weight: .medium, design: .monospaced))
        .foregroundStyle(.white.opacity(0.94))
        .padding(.horizontal, size * 0.145)
        .padding(.vertical, size * 0.105)
        .allowsHitTesting(false)
    }

    private var lcdHousing: some View {
        GeometryReader { proxy in
            let radius: CGFloat = min(18, proxy.size.width * 0.022)
            ZStack {
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .fill(LinearGradient(
                        colors: [Color(white: 0.48), Color(white: 0.055), Color(white: 0.24), Color(white: 0.025)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ))
                    .overlay(RoundedRectangle(cornerRadius: radius).stroke(Color.white.opacity(0.34), lineWidth: 1.3))
                    .shadow(color: .black.opacity(0.92), radius: 13, y: 7)

                RoundedRectangle(cornerRadius: max(12, radius - 4), style: .continuous)
                    .fill(Color.black)
                    .padding(5)
                    .overlay(RoundedRectangle(cornerRadius: max(12, radius - 4)).stroke(Color.white.opacity(0.18), lineWidth: 1).padding(5))

                CardioLCDView(
                    fingerPresent: fingerPresent,
                    bpm: bpm,
                    signalQuality: signalQuality,
                    ppg: ppg,
                    ppgTimestamps: ppgTimestamps,
                    ecg: ecg,
                    abp: abp,
                    inferenceStatus: inferenceStatus
                )
                .padding(7)
            }
        }
    }

    private var carbonFiberBackground: some View {
        GeometryReader { proxy in
            ZStack {
                LinearGradient(
                    colors: [Color(red: 0.17, green: 0.18, blue: 0.20), Color(red: 0.025, green: 0.029, blue: 0.034), Color(red: 0.10, green: 0.11, blue: 0.125)],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                )
                Canvas { context, size in
                    // Fine 2x2 twill weave: short interlaced fibres, not long parallel stripes.
                    let pitch = max(5.0, size.width / 72.0)
                    let rows = Int(size.height / pitch) + 2
                    let cols = Int(size.width / pitch) + 2

                    for row in 0..<rows {
                        for col in 0..<cols {
                            let x = CGFloat(col) * pitch
                            let y = CGFloat(row) * pitch
                            let phase = (row + col * 3) % 8
                            let bright = phase < 4
                            let horizontal = ((row + col) % 4) < 2
                            let strandColor = bright
                                ? Color.white.opacity(0.15)
                                : Color.black.opacity(0.38)

                            let strandRect: CGRect
                            if horizontal {
                                strandRect = CGRect(x: x + 0.35, y: y + pitch * 0.34,
                                                    width: pitch * 0.92, height: pitch * 0.30)
                            } else {
                                strandRect = CGRect(x: x + pitch * 0.34, y: y + 0.35,
                                                    width: pitch * 0.30, height: pitch * 0.92)
                            }
                            context.fill(Path(roundedRect: strandRect, cornerRadius: pitch * 0.10),
                                         with: .color(strandColor))
                            context.stroke(Path(roundedRect: strandRect.insetBy(dx: 0.25, dy: 0.25),
                                                cornerRadius: pitch * 0.08),
                                           with: .color(.white.opacity(bright ? 0.075 : 0.018)),
                                           lineWidth: 0.45)

                            // Fine diagonal fibre glint across each woven bundle.
                            var glint = Path()
                            glint.move(to: CGPoint(x: x + pitch * 0.16, y: y + pitch * 0.82))
                            glint.addLine(to: CGPoint(x: x + pitch * 0.82, y: y + pitch * 0.16))
                            context.stroke(glint, with: .color(.white.opacity(0.035)), lineWidth: 0.55)
                        }
                    }
                }
                LinearGradient(colors: [.black.opacity(0.12), .clear, .black.opacity(0.30)],
                               startPoint: .top, endPoint: .bottom)
            }
            .frame(width: proxy.size.width, height: proxy.size.height)
        }
        .ignoresSafeArea()
    }
}

private struct LensTickMarks: Shape {
    func path(in rect: CGRect) -> Path {
        var path = Path()
        let center = CGPoint(x: rect.midX, y: rect.midY)
        let radius = min(rect.width, rect.height) * 0.485
        for index in 0..<120 {
            let angle = Double(index) / 120 * .pi * 2 - .pi / 2
            let major = index % 10 == 0
            let inner = radius - (major ? 13 : 5)
            let outer = radius - 0.5
            path.move(to: CGPoint(x: center.x + CGFloat(cos(angle)) * inner, y: center.y + CGFloat(sin(angle)) * inner))
            path.addLine(to: CGPoint(x: center.x + CGFloat(cos(angle)) * outer, y: center.y + CGFloat(sin(angle)) * outer))
        }
        return path
    }
}
