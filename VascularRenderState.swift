import Foundation
import simd
import os

/// 4 档个体化血管美学风格（严格区分实测脉搏与视觉质感分级）
enum VascularVisualTier: Int, CaseIterable, Identifiable, Sendable {
    case youthful = 0   // Tier 1: 活力通透态
    case balanced = 1   // Tier 2: 均衡稳态（默认中性基准）
    case firm     = 2   // Tier 3: 致密韧性态
    case stiff    = 3   // Tier 4: 沉稳厚重态

    var id: Int { rawValue }

    var label: String {
        switch self {
        case .youthful: return "Tier 1 · Youthful"
        case .balanced: return "Tier 2 · Balanced"
        case .firm:     return "Tier 3 · Firm"
        case .stiff:    return "Tier 4 · Stiff"
        }
    }

    var normalizedTier: Float {
        Float(rawValue) / 3.0
    }

    var wallRoughness: Float {
        switch self {
        case .youthful: return 0.10
        case .balanced: return 0.35
        case .firm:     return 0.68
        case .stiff:    return 0.95
        }
    }

    var bulgeAmplitude: Float {
        switch self {
        case .youthful: return 1.00
        case .balanced: return 0.78
        case .firm:     return 0.50
        case .stiff:    return 0.28
        }
    }

    var curvature: Float {
        switch self {
        case .youthful: return 0.15
        case .balanced: return 0.45
        case .firm:     return 0.72
        case .stiff:    return 0.95
        }
    }
}

/// 纯值渲染快照：由 RealtimePPGProcessor / ZeroCopyCameraEngine 写入，60fps Metal 线程零阻塞读取
struct VascularRenderSnapshot: Sendable {
    var fingerPresence: Float = 0.0      // 0..1 手指贴合置信度
    var targetEmergence: Float = 0.0     // 0..1 血管从指尖向下生长充血进度
    var cameraRedGlow: Float = 0.75      // 0..1 相机红光实时亮度（联动接口背光）
    var signalConfidence: Float = 1.0    // 0..1 信号质量门控（NSQI）
    var livePulseValue: Float = 0.0      // 0..1 因果 IIR 实时脉搏瞬时幅值
    var beatTriggerCounter: UInt32 = 0   // 每次实测收缩峰递增，触发管壁鼓包波 + 红细胞推进脉冲
    var useLivePPGDrive: Bool = false    // true = 实测 PPG 驱动；false = 模拟演示节奏
    var bpm: Float = 72.0                // 当前心率（实测或模拟）
    var evmIntensity: Float = 0.25       // 指尖红光微搏动增强强度
    var visualTier: Float = 0.333        // 0..1 平滑插值档位
    var wallRoughness: Float = 0.35
    var bulgeAmplitude: Float = 0.78
    var vesselCurvature: Float = 0.45
    var useSimulatedFinger: Bool = false // 模拟器/调试演示模式
    var activeRBCInstanceCount: Int = 220 // 热节流动态粒子数 (220 / 150 / 96)
}

/// 线程安全无锁桥接层：避免 60Hz Metal 与 30Hz PPG 触发 SwiftUI 视图树重绘
final class VascularRenderStateBridge: @unchecked Sendable {
    private var lock = os_unfair_lock_s()
    private var snapshot = VascularRenderSnapshot()
    private var waveBuffer: [Float] = Array(repeating: 0, count: 105)

    func read() -> VascularRenderSnapshot {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return snapshot
    }

    func update(_ mutate: (inout VascularRenderSnapshot) -> Void) {
        os_unfair_lock_lock(&lock)
        mutate(&snapshot)
        os_unfair_lock_unlock(&lock)
    }

    func appendWaveSample(_ value: Float) {
        os_unfair_lock_lock(&lock)
        waveBuffer.removeFirst()
        waveBuffer.append(value)
        os_unfair_lock_unlock(&lock)
    }

    func resetWaveSamples() {
        os_unfair_lock_lock(&lock)
        waveBuffer = Array(repeating: 0, count: 105)
        os_unfair_lock_unlock(&lock)
    }

    func readWaveSamples() -> [Float] {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return waveBuffer
    }
}
