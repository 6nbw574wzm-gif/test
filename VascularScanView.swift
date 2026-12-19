import SwiftUI
import UIKit
import Metal

struct VascularScanView: View {
    @Environment(\.scenePhase) private var scenePhase
    var onReport: ((VascularScanReport, [Float], [Float], [Float], CardioABPMetrics?) -> Void)? = nil
    var onExit: (() -> Void)? = nil
    @AppStorage("hbl.userAge") private var savedUserAge = 65
    @AppStorage("hbl.cameraFPS") private var savedCameraFPS = 30
    @AppStorage("hbl.scanRounds") private var savedScanRounds = 1
    @AppStorage("hbl.customDurationEnabled") private var savedCustomDurationEnabled = false
    @AppStorage("hbl.customDuration") private var savedCustomDuration = 15.0
    @AppStorage("hbl.torchEnabled") private var savedTorchEnabled = true
    private let metalDevice: MTLDevice?
    private let renderBridge: VascularRenderStateBridge
    @StateObject private var cameraEngine: ZeroCopyCameraEngine
    @StateObject private var ppgProcessor: RealtimePPGProcessor
    @StateObject private var coordinator: ScanFlowCoordinator
    @StateObject private var cardioMonitor: CardioMonitorViewModel
    @StateObject private var thermalGuard = ThermalGuard()

    // 调试与验收控制（#if DEBUG）
    @State private var showDebugPanel = false
    @State private var simulatedFinger = false
    @State private var selectedTier: VascularVisualTier = .balanced
    @State private var mockBPM: Double = 73
    @State private var mockVascularAge: Double = 48
    @State private var torchEnabled = true

    init(
        onReport: ((VascularScanReport, [Float], [Float], [Float], CardioABPMetrics?) -> Void)? = nil,
        onExit: (() -> Void)? = nil
    ) {
        self.onReport = onReport
        self.onExit = onExit

        let dev = MTLCreateSystemDefaultDevice()
        let bridge = VascularRenderStateBridge()
        let camera = ZeroCopyCameraEngine(device: dev)
        let processor = RealtimePPGProcessor(renderBridge: bridge)
        let flow = ScanFlowCoordinator(
            processor: processor,
            renderBridge: bridge
        )

        self.metalDevice = dev
        self.renderBridge = bridge
        _cameraEngine = StateObject(wrappedValue: camera)
        _ppgProcessor = StateObject(wrappedValue: processor)
        _coordinator = StateObject(wrappedValue: flow)
        _cardioMonitor = StateObject(wrappedValue: CardioMonitorViewModel())
    }

    private var isActiveScan: Bool {
        switch coordinator.displayState {
        case .standby: return false
        default:       return true
        }
    }

    private var isStandby: Bool {
        if case .standby = coordinator.displayState { return true }
        return false
    }

    private var isWeakSignal: Bool {
        if case .measuring(_, _, _, let weak, _, _) = coordinator.displayState {
            return weak
        }
        return false
    }

    private var isOverPressed: Bool {
        if case .measuring(_, _, _, let weak, let pressed, _) = coordinator.displayState {
            return !weak && pressed
        }
        return false
    }

    private var isReportShowing: Bool {
        if case .report = coordinator.displayState { return true }
        return false
    }

    /// 贴肤前暂停 Metal 渲染，让用户看清全屏原生实景对准手臂内侧且零 GPU 发热
    private var shouldPauseMetal: Bool {
        if isReportShowing || scenePhase != .active { return true }
        if !simulatedFinger && isStandby { return true }
        return false
    }

    private var displayedProgress: Double {
        switch coordinator.displayState {
        case .standby:
            return 0.0
        case .fingerContact:
            return 0.03
        case .vascularEmergence(_, _, let step, _):
            switch step {
            case .settle:  return 0.06
            case .breathe: return 0.10
            case .still:   return 0.14
            }
        case .measuring(_, _, let progress, _, _, _):
            return 0.14 + progress * 0.86
        case .analyzing, .checkpoint, .completion, .report:
            return 1.0
        }
    }

    private var displayedBPM: Double? {
        if simulatedFinger {
            switch coordinator.displayState {
            case .measuring, .analyzing, .checkpoint, .completion, .report:
                return mockBPM
            default:
                return nil
            }
        }
        return ppgProcessor.currentBPM
    }

    private var displayedHRVText: String {
        if simulatedFinger {
            if case .measuring(_, _, let prog, _, _, _) = coordinator.displayState, prog >= 0.20 {
                return "42 ms"
            }
            if case .analyzing = coordinator.displayState { return "42 ms" }
            if case .completion = coordinator.displayState { return "42 ms" }
            return "--"
        }
        guard let hrv = ppgProcessor.currentHRV else { return "--" }
        return "\(Int(hrv.rounded())) ms"
    }

    private var displayedVascularAgeText: String? {
        if simulatedFinger {
            if case .measuring(_, _, _, _, _, let personalized) = coordinator.displayState, personalized {
                return "\(Int(mockVascularAge.rounded()))"
            }
            if case .analyzing = coordinator.displayState { return "\(Int(mockVascularAge.rounded()))" }
            if case .completion = coordinator.displayState { return "\(Int(mockVascularAge.rounded()))" }
            return nil
        }
        guard ppgProcessor.isVascularAgeConverged, let age = ppgProcessor.vascularAge else {
            return nil
        }
        return "\(Int(age.rounded()))"
    }

    private var displayedSignalLevel: Int {
        simulatedFinger ? 4 : ppgProcessor.signalLevel
    }

    /// 顶部胶囊双色拆分：主体文字白色 + 进度百分比暖金色（严格对齐目标图）
    private var topStatusParts: (primary: String, accent: String?) {
        switch coordinator.displayState {
        case .standby(let reading, let total):
            let text = total > 1 && reading > 1
                ? "Round \(reading)/\(total) · Place on forearm"
                : "Rest camera on inner forearm"
            return (text, nil)
        case .fingerContact(let reading, let total):
            let text = total > 1
                ? "Round \(reading)/\(total) · Detecting..."
                : "Detecting contact..."
            return (text, nil)
        case .vascularEmergence(let reading, let total, let step, let awaitingLock):
            let prefix = total > 1 ? "R\(reading)/\(total) · " : ""
            if awaitingLock {
                return ("\(prefix)Verifying pulse...", nil)
            }
            return ("\(prefix)\(step.instructionText)", nil)
        case .measuring(let reading, let total, _, let weak, _, _):
            if weak { return ("Hold steady...", nil) }
            let pct = Int(displayedProgress * 100)
            let label = total > 1 ? "Round \(reading)/\(total) · " : "Scanning · "
            return (label, "\(pct)%")
        case .analyzing(let reading, let total):
            return (total > 1 ? "Saving Round \(reading)/\(total)..." : "Finalizing...", nil)
        case .checkpoint(let done, let total):
            return ("Round \(done)/\(total) Saved · Next Round", nil)
        case .completion:
            return ("Scan Complete", nil)
        case .report:
            return ("", nil)
        }
    }

    private var bottomHintText: String {
        switch coordinator.displayState {
        case .standby:
            return "Rest rear camera gently on inner forearm · don't press"
        case .checkpoint:
            return "Keep resting gently for Round 2"
        case .measuring(_, _, _, let weak, let pressed, _):
            if weak { return "Hold steady · rest gently on skin" }
            if pressed { return "Touch more lightly" }
            return "Rest gently on inner forearm · keep steady"
        case .completion:
            return "Preparing your summary..."
        default:
            return "Rest gently on inner forearm · keep steady"
        }
    }

    var body: some View {
        ZStack {
            if case .report(let finalReport) = coordinator.displayState {
                VascularReportView(
                    report: finalReport,
                    phase7AArchiveURL: ppgProcessor.latestPhase7AArchiveURL,
                    phase7ASHA256: ppgProcessor.latestPhase7ASHA256,
                    phase7BResult: ppgProcessor.latestPhase7BResult
                ) {
                    withAnimation(.easeInOut(duration: 0.35)) {
                        UIApplication.shared.isIdleTimerDisabled = true
                        if simulatedFinger {
                            simulatedFinger = false
                            coordinator.stopSimulatedFlow()
                        }
                        cardioMonitor.stop()
                        cameraEngine.start(torchEnabled: torchEnabled, targetFPS: cameraEngine.activeTargetFPS)
                        coordinator.startSession()
                    }
                }
                .transition(.opacity)
                .onAppear {
                    onReport?(finalReport, cardioMonitor.ppg, cardioMonitor.ecg, cardioMonitor.abp, cardioMonitor.abpMetrics)
                }
            } else {
                HeartBeatLensInstrumentView(
                    cameraEngine: cameraEngine,
                    metalDevice: metalDevice,
                    renderBridge: renderBridge,
                    thermalProfile: thermalGuard.profile,
                    fingerPresent: ppgProcessor.isFingerPresent,
                    bpm: displayedBPM,
                    signalQuality: ppgProcessor.nsqi,
                    ppg: cardioMonitor.ppg,
                    ppgTimestamps: cardioMonitor.ppgTimestamps,
                    ecg: cardioMonitor.ecg,
                    abp: cardioMonitor.abp,
                    inferenceStatus: cardioMonitor.inferenceMessage
                )
                .transition(.opacity)
            }

            #if DEBUG
            if showDebugPanel && !isReportShowing {
                VStack {
                    phase5DebugDrawer
                        .padding(.top, 60)
                        .padding(.horizontal, 16)
                    Spacer()
                }
                .transition(.move(edge: .top).combined(with: .opacity))
            }
            #endif
            if isReportShowing, let onExit {
                VStack {
                    HStack {
                        Spacer()
                        Button(action: onExit) {
                            Image(systemName: "xmark").font(.system(size: 14, weight: .bold)).foregroundStyle(.white)
                                .frame(width: 38, height: 38).background(.black.opacity(0.45), in: Circle())
                        }.padding(.top, 58).padding(.trailing, 18)
                    }
                    Spacer()
                }.transition(.opacity)
            }
        }
        .animation(.easeInOut(duration: 0.30), value: isReportShowing)
        .onChange(of: thermalGuard.profile) { newProfile in
            applyThermalProfile(newProfile)
        }
        .onChange(of: ppgProcessor.isFingerPresent) { isPresent in
            if !isPresent { cardioMonitor.fingerRemoved() }
        }
        .onChange(of: isReportShowing) { showingReport in
            if showingReport {
                UIApplication.shared.isIdleTimerDisabled = false
                cardioMonitor.stop(preservingLatestResult: true)
                cameraEngine.stop()
            }
        }
        .onChange(of: scenePhase) { newPhase in
            switch newPhase {
            case .background:
                UIApplication.shared.isIdleTimerDisabled = false
                coordinator.stopSession()
                cardioMonitor.stop()
                cameraEngine.stop()
            case .active:
                if !isReportShowing && !simulatedFinger {
                    UIApplication.shared.isIdleTimerDisabled = true
                    cameraEngine.start(torchEnabled: torchEnabled, targetFPS: cameraEngine.activeTargetFPS)
                    coordinator.startSession()
                }
            default:
                break
            }
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            ppgProcessor.updateUserAge(savedUserAge)
            cameraEngine.setTargetFPS(savedCameraFPS)
            coordinator.scanScope = savedScanRounds == 2 ? .dualRound : .singleRound
            coordinator.customDurationSeconds = savedCustomDurationEnabled ? savedCustomDuration : nil
            torchEnabled = savedTorchEnabled
            applyThermalProfile(thermalGuard.profile)
            ppgProcessor.cameraEngineForDiagnostics = cameraEngine
            ppgProcessor.onCardioReadingArmed = { [weak cardioMonitor = cardioMonitor] in
                cardioMonitor?.beginReading()
            }
            ppgProcessor.onCardioPPGSample = { [weak cardioMonitor = cardioMonitor] timestamp, sample, phase, quality, overPressed in
                cardioMonitor?.ingest(
                    timestamp: timestamp,
                    normalizedSample: sample,
                    phase: phase,
                    signalQuality: quality,
                    isOverPressed: overPressed
                )
            }
            cameraEngine.bind(to: ppgProcessor)
            cameraEngine.start(torchEnabled: torchEnabled, targetFPS: cameraEngine.activeTargetFPS)
            coordinator.startSession()

            #if targetEnvironment(simulator)
            simulatedFinger = true
            coordinator.runSimulatedFullFlow(
                mockBPM: mockBPM,
                mockAge: mockVascularAge,
                tier: selectedTier
            )
            #endif
        }
        .onDisappear {
            UIApplication.shared.isIdleTimerDisabled = false
            coordinator.stopSession()
            cardioMonitor.stop()
            cameraEngine.stop()
        }
    }

    // MARK: - L4 HUD Layer (Top Glass Pill + Seamless Frameless Bottom Scrim HUD)

    private var scanningHUDLayer: some View {
        VStack(spacing: 0) {
            // 顶部：居中磨砂玻璃状态胶囊 + 右上圆形设置/调试按钮
            ZStack {
                topStatusCapsule

                #if DEBUG
                HStack {
                    Spacer()
                    Button {
                        withAnimation(.spring(response: 0.32, dampingFraction: 0.82)) {
                            showDebugPanel.toggle()
                        }
                    } label: {
                        Image(systemName: showDebugPanel ? "xmark" : "gearshape")
                            .font(.system(size: 17, weight: .regular))
                            .foregroundStyle(.white.opacity(0.88))
                            .frame(width: 40, height: 40)
                            .background(
                                Color(red: 0.08, green: 0.035, blue: 0.04).opacity(0.60),
                                in: Circle()
                            )
                            .overlay(
                                Circle()
                                    .stroke(Color(red: 1.0, green: 0.84, blue: 0.78).opacity(0.20), lineWidth: 0.85)
                            )
                    }
                }
                .padding(.horizontal, 18)
                #endif
            }
            .padding(.top, 10)

            Spacer()

            // 底部无框极简医疗仪表区（直接悬浮在全宽渐隐暗幕上，彻底告别笨重圆角卡片）
            VStack(spacing: 12) {
                HStack(alignment: .bottom, spacing: 10) {
                    // 左下：大号实时心率 + 搏动红心 + BPM
                    VStack(alignment: .leading, spacing: 0) {
                        HStack(alignment: .top, spacing: 8) {
                            Text(displayedBPM.map { "\(Int($0.rounded()))" } ?? "--")
                                .font(.system(size: 58, weight: .regular, design: .rounded))
                                .monospacedDigit()
                                .foregroundStyle(.white)
                                .shadow(color: .black.opacity(0.60), radius: 8, y: 2)
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)

                            PulsingHeartIcon(
                                bpm: displayedBPM ?? 72.0,
                                active: displayedBPM != nil
                            )
                            .padding(.top, 10)
                        }

                        Text("BPM")
                            .font(.system(size: 18, weight: .light, design: .rounded))
                            .tracking(1.6)
                            .foregroundStyle(.white.opacity(0.60))
                    }

                    Spacer(minLength: 8)

                    // 右下：HRV · Age（收敛后淡入）· Signal 绿柱
                    HStack(spacing: 7) {
                        MetricInlineLabel(title: "HRV", value: displayedHRVText)

                        if let vAgeText = displayedVascularAgeText {
                            Text("•").foregroundStyle(.white.opacity(0.32))
                            MetricInlineLabel(
                                title: "Age",
                                value: vAgeText,
                                accent: Color(red: 1.0, green: 0.80, blue: 0.42)
                            )
                            .transition(.opacity.combined(with: .scale(scale: 0.92)))
                        }

                        Text("•").foregroundStyle(.white.opacity(0.32))
                        HStack(spacing: 5) {
                            Text("Signal")
                                .font(.system(size: 14, weight: .regular))
                                .foregroundStyle(.white.opacity(0.60))
                            SignalBarsView(level: displayedSignalLevel)
                        }
                    }
                    .animation(.easeOut(duration: 0.65), value: displayedVascularAgeText)
                    .lineLimit(1)
                    .minimumScaleFactor(0.76)
                    .fixedSize(horizontal: false, vertical: true)
                    .shadow(color: .black.opacity(0.65), radius: 6, y: 1)
                    .padding(.bottom, 6)
                }
                .padding(.horizontal, 22)

                // 全宽青蓝荧光实时 PPG 脉搏波（无离屏模糊，双层轻量描边发光）
                LiveCyanPulseWaveform(
                    renderBridge: renderBridge,
                    useSimulatedWave: simulatedFinger,
                    simBPM: mockBPM,
                    isActive: isActiveScan
                )
                .frame(height: 46)
                .padding(.horizontal, 14)

                // 底部极简提示（弱信号或重按时柔亮琥珀金，无弹窗打断）
                Text(bottomHintText)
                    .font(.system(size: 13.5, weight: .regular))
                    .foregroundStyle((isWeakSignal || isOverPressed)
                                     ? Color(red: 1.0, green: 0.78, blue: 0.42).opacity(0.95)
                                     : .white.opacity(0.56))
                    .animation(.easeInOut(duration: 0.25), value: isWeakSignal || isOverPressed)
                    .lineLimit(1)
                    .minimumScaleFactor(0.84)
                    .padding(.horizontal, 16)
                    .padding(.bottom, 10)
            }
        }
    }

    private var topStatusAttributedText: AttributedString {
        let parts = topStatusParts
        var result = AttributedString(parts.primary)
        result.foregroundColor = .white.opacity(0.94)
        if let accent = parts.accent {
            var accentStr = AttributedString(accent)
            accentStr.foregroundColor = Color(red: 1.0, green: 0.78, blue: 0.36)
            result.append(accentStr)
        }
        return result
    }

    private var topStatusCapsule: some View {
        HStack(spacing: 10) {
            // 迷你环形进度指示器
            ZStack {
                Circle()
                    .stroke(.white.opacity(0.22), lineWidth: 2.2)
                Circle()
                    .trim(from: 0.0, to: max(isActiveScan ? 0.08 : 0.0, displayedProgress))
                    .stroke(
                        LinearGradient(
                            colors: [
                                Color(red: 1.0, green: 0.84, blue: 0.44),
                                Color(red: 1.0, green: 0.50, blue: 0.34)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        ),
                        style: StrokeStyle(lineWidth: 2.2, lineCap: .round)
                    )
                    .rotationEffect(.degrees(-90))
                    .animation(.easeOut(duration: 0.30), value: displayedProgress)
            }
            .frame(width: 18, height: 18)

            // 单一 AttributedString 渲染双色文案（根除双 Text + numericText 过渡吞掉个位数 Bug）
            Text(topStatusAttributedText)
                .font(.system(size: 16, weight: .medium, design: .rounded))
                .monospacedDigit()
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 10)
        .background(
            Color(red: 0.08, green: 0.035, blue: 0.04).opacity(0.62),
            in: Capsule()
        )
        .overlay(
            Capsule()
                .stroke(
                    LinearGradient(
                        colors: [
                            Color(red: 1.0, green: 0.84, blue: 0.78).opacity(0.24),
                            Color(red: 1.0, green: 0.84, blue: 0.78).opacity(0.08)
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    ),
                    lineWidth: 0.85
                )
        )
        .shadow(color: .black.opacity(0.42), radius: 10, y: 3)
    }

    private func applyThermalProfile(_ profile: ThermalRenderProfile) {
        renderBridge.update {
            $0.activeRBCInstanceCount = profile.rbcInstanceCount
        }
    }

    #if DEBUG
    private var phase5DebugDrawer: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Phase 7B · Dual-Track IBI + VPG/APG")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.white)
                Spacer()
                Toggle("Sim Flow", isOn: $simulatedFinger)
                    .labelsHidden()
                    .tint(.red)
                    .onChange(of: simulatedFinger) { newVal in
                        if newVal {
                            coordinator.runSimulatedFullFlow(
                                mockBPM: mockBPM,
                                mockAge: mockVascularAge,
                                tier: selectedTier
                            )
                        } else {
                            coordinator.stopSimulatedFlow()
                        }
                    }
                Text("Sim")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.75))
            }

            // Phase 7A: 30fps / 60fps ABBA 采集帧率切换（指尖模式，旧 30Hz 算法自动隔离）
            HStack(spacing: 8) {
                Text("Capture FPS")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.75))
                Picker("Capture FPS", selection: Binding(
                    get: { cameraEngine.activeTargetFPS },
                    set: { cameraEngine.setTargetFPS($0) }
                )) {
                    Text("30 fps").tag(30)
                    Text("60 fps").tag(60)
                }
                .pickerStyle(.segmented)
            }

            // Phase 7A 实时 PTS / 曝光 / ISO 探针
            let liveCam = cameraEngine.diagnosticsRecorder.currentLiveStats()
            HStack(spacing: 8) {
                Text(String(format: "Act %.1f fps · Jit %.1fms", liveCam.actualFPS, liveCam.jitterMs))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.cyan)
                Spacer()
                Text(String(format: "ISO %.0f · %.1fms", liveCam.currentISO, liveCam.currentExposureMs))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.white.opacity(0.82))
            }

            // 单轮 / 双轮切换
            Picker("Scope", selection: Binding(
                get: { coordinator.scanScope },
                set: { newScope in
                    coordinator.switchScope(to: newScope)
                    if simulatedFinger {
                        coordinator.runSimulatedFullFlow(
                            mockBPM: mockBPM,
                            mockAge: mockVascularAge,
                            tier: selectedTier
                        )
                    }
                }
            )) {
                ForEach(ScanFlowScope.allCases) { scope in
                    Text(scope.title).tag(scope)
                }
            }
            .pickerStyle(.segmented)

            // 实时硬件 & CoreML 诊断
            HStack(spacing: 10) {
                Label(ppgProcessor.isCoreMLReady ? "ML Ready" : "ML Missing",
                      systemImage: ppgProcessor.isCoreMLReady ? "cpu.fill" : "exclamationmark.triangle")
                    .font(.caption2)
                    .foregroundStyle(ppgProcessor.isCoreMLReady ? .green : .red)

                Label(ppgProcessor.isHardwareLocked ? "AE Locked" : "Adaptive",
                      systemImage: ppgProcessor.isHardwareLocked ? "lock.fill" : "lock.open")
                    .font(.caption2)
                    .foregroundStyle(ppgProcessor.isHardwareLocked ? .green : .orange)

                Text(String(format: "NSQI %.2f", ppgProcessor.nsqi))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.white.opacity(0.8))
            }

            HStack(spacing: 10) {
                let ageStr = ppgProcessor.vascularAge.map { String(format: "%.1f", $0) } ?? "--"
                Text("ML Age: \(ageStr) (n=\(ppgProcessor.mlSampleCount))")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.yellow)
                Spacer()
                Text(ppgProcessor.isVascularAgeConverged ? ppgProcessor.activeVisualTier.label : "Neutral (T2)")
                    .font(.caption2)
                    .foregroundStyle(ppgProcessor.isVascularAgeConverged ? .green : .white.opacity(0.65))
            }

            // MQI 与防重按实时观测
            HStack(spacing: 10) {
                Text(String(format: "MQI %.2f", ppgProcessor.morphologyQuality))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(ppgProcessor.morphologyQuality >= 0.75 ? .green : .orange)
                Text("Pk \(ppgProcessor.lastPeakIndex) · W \(ppgProcessor.lastTop80Width)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.white.opacity(0.8))
                Spacer()
                Text(ppgProcessor.isFingerOverPressed ? "Too Heavy" : "Light OK")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(ppgProcessor.isFingerOverPressed ? .orange : .green)
            }

            // 用户年龄滑块
            HStack {
                Text("User \(ppgProcessor.userChronologicalAge)y")
                    .font(.caption2.monospacedDigit())
                    .frame(width: 62, alignment: .leading)
                Slider(
                    value: Binding(
                        get: { Double(ppgProcessor.userChronologicalAge) },
                        set: { ppgProcessor.updateUserAge(Int($0)) }
                    ),
                    in: 20...90,
                    step: 1
                )
            }

            // 热节流实时状态与模拟压测切换
            HStack(spacing: 8) {
                Label("Thermal: \(thermalGuard.stateLabel)", systemImage: "thermometer.medium")
                    .font(.caption2)
                    .foregroundStyle(thermalGuard.effectiveState == .nominal ? .green : .orange)
                Spacer()
                Text(thermalGuard.profile.badgeText)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.cyan)
            }

            Picker("Sim Thermal", selection: Binding(
                get: { thermalGuard.debugOverrideState ?? .nominal },
                set: { newState in
                    thermalGuard.debugOverrideState = (newState == .nominal) ? nil : newState
                }
            )) {
                Text("Auto").tag(ProcessInfo.ThermalState.nominal)
                Text("Serious").tag(ProcessInfo.ThermalState.serious)
                Text("Critical").tag(ProcessInfo.ThermalState.critical)
            }
            .pickerStyle(.segmented)

            HStack {
                Toggle("Fast 8s Round", isOn: Binding(
                    get: { coordinator.fastTestMode },
                    set: { coordinator.toggleFastTestMode($0) }
                ))
                .font(.caption)
                .tint(.cyan)
            }

            Toggle(cameraEngine.isTorchOn ? "Rear Flash Torch (ON)" : "Rear Flash Torch (OFF)", isOn: $torchEnabled)
                .font(.caption)
                .tint(.orange)
                .onChange(of: torchEnabled) { on in
                    cameraEngine.setTorch(enabled: on)
                }
        }
        .padding(14)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .stroke(.white.opacity(0.14), lineWidth: 0.8)
        )
    }
    #endif
}

// MARK: - Minimalist Medical HUD Subviews

private struct PulsingHeartIcon: View {
    let bpm: Double
    let active: Bool

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 15.0, paused: !active)) { timeline in
            let t = timeline.date.timeIntervalSinceReferenceDate
            let phase = (t * (bpm / 60.0)).truncatingRemainder(dividingBy: 1.0)
            let beat = active ? exp(-pow((phase - 0.14) / 0.09, 2.0)) : 0.0
            let scale = 1.0 + 0.18 * beat

            Image(systemName: "heart.fill")
                .font(.system(size: 18))
                .foregroundStyle(
                    LinearGradient(
                        colors: [Color(red: 1.0, green: 0.40, blue: 0.44), Color(red: 0.94, green: 0.16, blue: 0.28)],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
                .scaleEffect(scale)
                .shadow(color: Color.red.opacity(0.50 * beat), radius: 6)
                .opacity(active ? 1.0 : 0.36)
        }
    }
}

private struct MetricInlineLabel: View {
    let title: String
    let value: String
    var accent: Color = .white.opacity(0.95)

    var body: some View {
        HStack(spacing: 4) {
            Text(title)
                .font(.system(size: 14, weight: .regular))
                .foregroundStyle(.white.opacity(0.60))
            Text(value)
                .font(.system(size: 14.5, weight: .semibold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(accent)
        }
    }
}

private struct SignalBarsView: View {
    let level: Int

    var body: some View {
        HStack(alignment: .bottom, spacing: 2.5) {
            ForEach(0..<4, id: \.self) { idx in
                RoundedRectangle(cornerRadius: 1.3)
                    .fill(idx < level ? Color(red: 0.14, green: 0.88, blue: 0.50) : .white.opacity(0.22))
                    .frame(width: 3.0, height: 4.5 + CGFloat(idx) * 2.8)
            }
        }
    }
}

private struct LiveCyanPulseWaveform: View {
    let renderBridge: VascularRenderStateBridge
    let useSimulatedWave: Bool
    let simBPM: Double
    let isActive: Bool

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 20.0, paused: !isActive)) { timeline in
            let now = timeline.date.timeIntervalSinceReferenceDate
            Canvas { ctx, size in
                let midY = size.height * 0.54
                let amp = isActive ? size.height * 0.42 : size.height * 0.03
                var path = Path()

                if useSimulatedWave {
                    let freq = simBPM / 60.0
                    let samples = 120
                    for i in 0...samples {
                        let normX = Double(i) / Double(samples)
                        let x = normX * size.width
                        let phase = (normX * 4.2 - now * freq).truncatingRemainder(dividingBy: 1.0)
                        let p = phase < 0 ? phase + 1.0 : phase
                        let systolic = exp(-pow((p - 0.18) / 0.065, 2.0))
                        let dicrotic = 0.28 * exp(-pow((p - 0.44) / 0.085, 2.0))
                        let dip = -0.14 * exp(-pow((p - 0.30) / 0.045, 2.0))
                        let edgeFade = pow(sin(normX * .pi), 0.35)
                        let y = midY - (systolic + dicrotic + dip) * amp * edgeFade
                        if i == 0 { path.move(to: CGPoint(x: x, y: y)) }
                        else { path.addLine(to: CGPoint(x: x, y: y)) }
                    }
                } else {
                    let samples = renderBridge.readWaveSamples()
                    let count = samples.count
                    if count > 1 {
                        // 自适应峰谷视觉增益，让前臂柔和脉搏波同样呈现舒展流畅的峰谷起伏
                        let maxAbs = max(0.28, samples.reduce(0.0) { max($0, abs(Double($1))) })
                        let autoGain = min(1.85, 0.92 / maxAbs)
                        for i in 0..<count {
                            let normX = Double(i) / Double(count - 1)
                            let x = normX * size.width
                            let edgeFade = pow(sin(normX * .pi), 0.35)
                            let rawVal = isActive ? tanh(Double(samples[i]) * autoGain * 1.15) : 0.0
                            let y = midY - rawVal * amp * edgeFade
                            if i == 0 {
                                path.move(to: CGPoint(x: x, y: y))
                            } else {
                                let prevNormX = Double(i - 1) / Double(count - 1)
                                let prevX = prevNormX * size.width
                                let prevEdge = pow(sin(prevNormX * .pi), 0.35)
                                let prevRaw = isActive ? tanh(Double(samples[i - 1]) * autoGain * 1.15) : 0.0
                                let prevY = midY - prevRaw * amp * prevEdge
                                let midX = (prevX + x) * 0.5
                                path.addQuadCurve(
                                    to: CGPoint(x: midX, y: (prevY + y) * 0.5),
                                    control: CGPoint(x: prevX, y: prevY)
                                )
                                if i == count - 1 {
                                    path.addLine(to: CGPoint(x: x, y: y))
                                }
                            }
                        }
                    }
                }

                let cyan = Color(red: 0.22, green: 0.86, blue: 1.0)
                let core = Color(red: 0.72, green: 0.96, blue: 1.0)
                // 三层轻量无模糊荧光描边（零离屏模糊开销，质感饱满通透）
                ctx.stroke(
                    path,
                    with: .color(cyan.opacity(0.14)),
                    style: StrokeStyle(lineWidth: 9.0, lineCap: .round, lineJoin: .round)
                )
                ctx.stroke(
                    path,
                    with: .color(cyan.opacity(0.32)),
                    style: StrokeStyle(lineWidth: 4.5, lineCap: .round, lineJoin: .round)
                )
                ctx.stroke(
                    path,
                    with: .linearGradient(
                        Gradient(colors: [cyan.opacity(0.25), core, cyan, core, cyan.opacity(0.25)]),
                        startPoint: .zero,
                        endPoint: CGPoint(x: size.width, y: 0)
                    ),
                    style: StrokeStyle(lineWidth: 2.2, lineCap: .round, lineJoin: .round)
                )
            }
        }
    }
}
